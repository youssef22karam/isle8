import { srgb } from './TerrainShading.js';

// Keep the ground shader small enough for mobile WebGPU compilers. The original
// multi-branch rock/bed shader exceeded the practical pipeline budget on some
// devices: foliage rendered, but the only mesh carrying the ground did not.
export const GROUND_LIGHTING = /* wgsl */`
fn materialSunModulation( P: vec3f, N: vec3f ) -> vec3f {
  return vec3f( terrainSunShadowAt( P ) );
}
`;

export const GROUND_SURFACE = /* wgsl */`
  let xz = in.P.xz;
  let h = in.P.y;
  let nr = terrainNormalRock( xz );
  let sp = terrainSplat( xz );
  let inland = terrainInland( xz );
  let n = normalize( vec3f( nr.x, sqrt( max( 0.0025, 1.0 - dot( nr.xy, nr.xy ) ) ), nr.y ) );
  let slope = 1.0 - n.y;

  // The same tileable source serves sand grains, earth, and mountain-scale
  // colour breakup. All texture reads are outside divergent control flow.
  let broad = textureSample( terrainDetailTex, smpLinearRepeat, xz / 176.0 ).w;
  let pattern = textureSample( terrainDetailTex, smpLinearRepeat, xz / 38.0 + 0.37 ).y;
  let grain = textureSample( terrainDetailTex, smpAniso4Repeat, xz / 2.6 ).z;
  let fleck = textureSample( terrainDetailTex, smpAniso4Repeat, xz / 0.58 + 0.23 ).x;
  let variation = clamp( 0.77 + broad * 0.24 + pattern * 0.19 + ( grain - 0.5 ) * 0.09, 0.72, 1.14 );

  let sand = mix( ${ srgb( 0.79, 0.70, 0.53 ) }, ${ srgb( 0.95, 0.89, 0.73 ) }, broad );
  let meadow = mix( ${ srgb( 0.18, 0.28, 0.075 ) }, ${ srgb( 0.36, 0.40, 0.15 ) }, pattern );
  let jungle = mix( ${ srgb( 0.085, 0.16, 0.055 ) }, ${ srgb( 0.22, 0.29, 0.10 ) }, broad );
  let rock = mix( ${ srgb( 0.20, 0.19, 0.18 ) }, ${ srgb( 0.49, 0.46, 0.41 ) }, broad * 0.65 + pattern * 0.35 );
  let forest = smoothstep( 11.0, 75.0, h + ( broad - 0.5 ) * 27.0 );
  var earth = mix( meadow, jungle, clamp( forest + slope * 1.25, 0.0, 1.0 ) );
  earth = mix( earth, ${ srgb( 0.29, 0.23, 0.16 ) }, sp.y * 0.75 );
  let beach = clamp( sp.x * ( 1.0 - smoothstep( 3.0, 10.0, h ) ), 0.0, 1.0 );
  let bare = clamp( nr.z * 0.86 + smoothstep( 0.22, 0.55, slope ) * 0.64, 0.0, 1.0 );
  var color = mix( earth, sand, beach );
  color = mix( color, rock, bare );

  // A continuous wet margin binds white beaches to clear shallow water.
  let wet = ( 1.0 - smoothstep( 0.10, 1.45, h ) ) * beach;
  color = mix( color, sand * vec3f( 0.53, 0.59, 0.61 ), wet * 0.77 );
  let bank = inland.w * ( 1.0 - smoothstep( 0.0, 2.1, h ) ) * ( 1.0 - beach );
  color = mix( color, mix( ${ srgb( 0.12, 0.13, 0.085 ) }, ${ srgb( 0.28, 0.24, 0.15 ) }, pattern ), bank * 0.83 );

  var seabed = mix( ${ srgb( 0.86, 0.82, 0.68 ) }, ${ srgb( 0.59, 0.63, 0.54 ) }, smoothstep( 1.0, 30.0, -h ) );
  seabed = mix( seabed, ${ srgb( 0.14, 0.23, 0.13 ) }, sp.z * 0.76 );
  seabed = mix( seabed, ${ srgb( 0.40, 0.36, 0.32 ) }, sp.w * 0.56 );
  let lakeBed = mix( ${ srgb( 0.66, 0.65, 0.49 ) }, ${ srgb( 0.24, 0.30, 0.23 ) }, smoothstep( 2.0, 12.0, -h ) * 0.7 + pattern * 0.28 );
  let riverBed = mix( ${ srgb( 0.56, 0.52, 0.39 ) }, ${ srgb( 0.29, 0.32, 0.27 ) }, pattern );
  let peat = mix( ${ srgb( 0.15, 0.13, 0.09 ) }, ${ srgb( 0.29, 0.24, 0.14 ) }, broad );
  let freshTotal = max( inland.x + inland.y + inland.z, 0.001 );
  let freshBed = ( lakeBed * inland.x + riverBed * inland.y + peat * inland.z ) / freshTotal;
  seabed = mix( seabed, freshBed, inland.w );
  color = mix( color, seabed, 1.0 - smoothstep( -0.35, 0.18, h ) );

  s.albedo = color * variation;
  // The normal-map slope is important on cliffs, while restrained fine
  // perturbation gives sand and soil a readable surface close to the eye.
  let micro = ( 1.0 - smoothstep( 25.0, 110.0, length( in.P - frame.cameraPos ) ) ) * ( 1.0 - bare * 0.55 );
  s.normal = normalize( n + vec3f( ( grain - 0.5 ) * 0.13, 0.0, ( fleck - 0.5 ) * 0.13 ) * micro );
  s.roughness = mix( 0.91, 0.40, wet );
  s.ao = clamp( nr.w * ( 0.9 + pattern * 0.14 ), 0.48, 1.0 );
`;