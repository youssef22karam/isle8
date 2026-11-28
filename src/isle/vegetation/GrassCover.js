import {
	Vector2, Vector3, Mesh, InstancedBufferGeometry,
	Float32BufferAttribute, InstancedInterleavedBuffer, InterleavedBufferAttribute,
} from '../engine/index.js';
import { ShaderModule, UniformBlock, Material, commonModule } from '../engine/webgpu.js';
import { G } from '../core/Globals.js';
import { LAYERS } from '../core/SceneRenderer.js';
import { srgb } from '../world/terrain/TerrainShading.js';
import { mulberry32 } from './FloraTextures.js';

const GRASS_CELL = 12; // metres per streaming grass cell
const GRASS_REC = 8; // aTuft(x, y, z, scale), aStyle(yaw, tint, kind, phase)

const sstep = ( a, b, x ) => {

	const t = Math.min( 1, Math.max( 0, ( x - a ) / ( b - a ) ) );
	return t * t * ( 3 - 2 * t );

};

function hashGrid( ix, iz, salt ) {

	let r = ( Math.imul( ix | 0, 668265261 ) ^ Math.imul( iz | 0, 374761393 ) ^ Math.imul( salt | 0, 625341585 ) ) >>> 0;
	r = Math.imul( r ^ ( r >>> 15 ), 2246822507 );
	r = Math.imul( r ^ ( r >>> 13 ), 3266489909 );
	return ( ( r ^ ( r >>> 16 ) ) >>> 0 ) / 4294967296;

}

function vnoise2( x, z, salt = 7 ) {

	const ix = Math.floor( x ), iz = Math.floor( z );
	let fx = x - ix, fz = z - iz;
	fx = fx * fx * ( 3 - 2 * fx );
	fz = fz * fz * ( 3 - 2 * fz );
	const a = hashGrid( ix, iz, salt );
	const b = hashGrid( ix + 1, iz, salt );
	const c = hashGrid( ix, iz + 1, salt );
	const d = hashGrid( ix + 1, iz + 1, salt );
	return ( a + ( b - a ) * fx ) * ( 1 - fz ) + ( c + ( d - c ) * fx ) * fz;

}

const TIERS = {
	high: { nearSpacing: 0.40, farSpacing: 0.90, nearRadius: 50, farRadius: 132, nearCap: 54000, farCap: 65000 },
	balanced: { nearSpacing: 0.45, farSpacing: 1.02, nearRadius: 44, farRadius: 120, nearCap: 40000, farCap: 48000 },
	light: { nearSpacing: 0.58, farSpacing: 1.24, nearRadius: 34, farRadius: 95, nearCap: 20000, farCap: 26000 },
};

// Adapted & enhanced from island29's `Ys` multi-blade curved tuft builder (part10.js):
// Opaque tapered curved blades with zero alpha-discard overdraw.
function buildGrassTuftGeometry( { blades, segs, spread, widthScale, seed, capacity } ) {

	const rand = mulberry32( seed );
	const pos = [];
	const nor = [];
	const bladeAttr = []; // x: t along blade (0..1), y: per-blade random id (0..1)
	const idx = [];

	const knots = [];
	for ( let k = 0; k < segs; k ++ ) knots.push( k / segs );

	for ( let b = 0; b < blades; b ++ ) {

		const ang = ( b / blades ) * Math.PI * 2 + ( rand() - 0.5 ) * 0.65;
		const dist = spread * Math.sqrt( rand() );
		const ox = Math.cos( ang ) * dist;
		const oz = Math.sin( ang ) * dist;

		const faceYaw = rand() * Math.PI;
		const fx = Math.cos( faceYaw ), fz = Math.sin( faceYaw );
		const lx = - fz, lz = fx;

		const hMul = 0.62 + 0.44 * rand();
		const droop = ( 0.14 + 0.42 * rand() ) * ( rand() < 0.5 ? 1 : - 1 );
		const halfW0 = ( 0.028 + 0.020 * rand() ) * widthScale;
		const bladeRnd = rand();
		const baseV = pos.length / 3;

		const pushRow = ( t, w ) => {

			const archX = lx * droop * t * t;
			const archZ = lz * droop * t * t;
			const y = hMul * t * ( 1 - 0.11 * t * t );
			const ny = 0.36 + 0.42 * t;
			const nl = Math.hypot( lx, ny, lz ) || 1;
			const sn = Math.sign( droop ) || 1;

			if ( w > 0 ) {

				for ( const side of [ - 1, 1 ] ) {

					pos.push( ox + archX + fx * w * side, y, oz + archZ + fz * w * side );
					nor.push( ( lx * sn ) / nl, ny / nl, ( lz * sn ) / nl );
					bladeAttr.push( t, bladeRnd );

				}

			} else {

				pos.push( ox + archX, y, oz + archZ );
				nor.push( ( lx * sn ) / nl, ny / nl, ( lz * sn ) / nl );
				bladeAttr.push( t, bladeRnd );

			}

		};

		for ( const t of knots ) pushRow( t, halfW0 * ( 1 - 0.52 * t * t ) );
		pushRow( 1.0, 0.0 );

		for ( let s = 0; s < segs - 1; s ++ ) {

			const r0 = baseV + s * 2;
			idx.push( r0, r0 + 1, r0 + 2, r0 + 2, r0 + 1, r0 + 3 );

		}
		const tipBase = baseV + ( segs - 1 ) * 2;
		idx.push( tipBase, tipBase + 1, tipBase + 2 );

	}

	const geometry = new InstancedBufferGeometry();
	geometry.setAttribute( 'position', new Float32BufferAttribute( pos, 3 ) );
	geometry.setAttribute( 'normal', new Float32BufferAttribute( nor, 3 ) );
	geometry.setAttribute( 'aBlade', new Float32BufferAttribute( bladeAttr, 2 ) );
	geometry.setIndex( idx );

	const data = new Float32Array( capacity * GRASS_REC );
	const buffer = new InstancedInterleavedBuffer( data, GRASS_REC );
	geometry.setAttribute( 'aTuft', new InterleavedBufferAttribute( buffer, 4, 0 ) );
	geometry.setAttribute( 'aStyle', new InterleavedBufferAttribute( buffer, 4, 4 ) );
	geometry.instanceCount = 0;

	return { geometry, data, buffer, capacity };

}

const S = srgb;

const GRASS_WGSL = /* wgsl */`
fn grHash21( p: vec2f ) -> f32 {
	var p3 = fract( vec3f( p.xyx ) * 0.1031 );
	p3 += dot( p3, p3.yzx + 33.33 );
	return fract( ( p3.x + p3.y ) * p3.z );
}

fn grNoise( p: vec2f ) -> f32 {
	let i = floor( p );
	let f = fract( p );
	let u = f * f * ( 3.0 - 2.0 * f );
	let a = grHash21( i );
	let b = grHash21( i + vec2f( 1.0, 0.0 ) );
	let c = grHash21( i + vec2f( 0.0, 1.0 ) );
	let d = grHash21( i + vec2f( 1.0, 1.0 ) );
	return mix( mix( a, b, u.x ), mix( c, d, u.x ), u.y );
}
`;

function createGrassMaterial( { name, sharedModule, terrainGPU, isFar } ) {

	const modules = [ sharedModule ];
	if ( terrainGPU && terrainGPU.sunModulationModule ) modules.push( terrainGPU.sunModulationModule );

	const mat = new Material( {
		name,
		side: 'double',
		roughness: 0.62,
		modules,
		attributes: {
			aBlade: 'vec2f',
			aTuft: 'vec4f',
			aStyle: 'vec4f',
		},
		varyings: {
			vCol: 'vec3f',
			vT: 'f32',
			vGust: 'f32',
			vKind: 'f32',
		},
		vertex: /* wgsl */`
	let base = v.aTuft.xyz;
	let hScale = v.aTuft.w;
	let yaw = v.aStyle.x * 6.2831853;
	let instTint = v.aStyle.y;
	let kind = v.aStyle.z; // 0 meadow sward, 1 coastal dune grass, 2 lush lakeside turf, 3 tall wild plume
	let phaseSeed = v.aStyle.w;

	let dist = distance( grassParams.camPos, base );
	${ isFar
		? `let fadeIn = smoothstep( grassParams.nearR - 9.0, grassParams.nearR - 1.5, dist );
	let fadeOut = 1.0 - smoothstep( grassParams.farR * 0.74, grassParams.farR, dist );
	let edge = fadeIn * fadeOut;`
		: `let edge = 1.0 - smoothstep( grassParams.nearR * 0.80, grassParams.nearR, dist );` }

	let dune = clamp( 1.0 - abs( kind - 1.0 ), 0.0, 1.0 );
	let lakeTurf = clamp( 1.0 - abs( kind - 2.0 ), 0.0, 1.0 );
	let plume = clamp( 1.0 - abs( kind - 3.0 ), 0.0, 1.0 );

	let H = grassParams.bladeH * hScale * edge * ( 1.0 + 0.42 * dune + 0.14 * lakeTurf + 0.48 * plume );
	if ( H < 0.005 ) {
		v.useWorld = true;
		v.worldPos = vec3f( base.x, -9999.0, base.z );
		v.worldNormal = vec3f( 0.0, 1.0, 0.0 );
		o.vCol = vec3f( 0.0 );
		o.vT = 0.0;
		o.vGust = 0.0;
		o.vKind = 0.0;
		return;
	}

	let cy = cos( yaw );
	let sy = sin( yaw );
	let t = v.aBlade.x;
	let bladeR = v.aBlade.y;
	let t2 = t * t;

	var pos = v.position;
	let spreadMul = ( 1.0 - 0.25 * dune ) * ( ${ isFar ? '1.28' : '1.0' } );
	let rx = pos.x * cy + pos.z * sy;
	let rz = -pos.x * sy + pos.z * cy;
	pos.x = rx * spreadMul;
	pos.z = rz * spreadMul;
	pos.y *= H;

	// Travelling gust wave + per-blade natural oscillation in virtual world space
	let wXZ = base.xz + grassParams.worldOffset;
	let wd = grassParams.windDir;
	let perp = vec2f( -wd.y, wd.x );
	let gust = smoothstep( 0.28, 0.82, grNoise( ( wXZ - grassParams.gustOffset ) * 0.036 ) * 0.68
		+ grNoise( ( wXZ - grassParams.gustOffset * 1.25 ) * 0.085 + 4.3 ) * 0.32 );
	let osc = sin( grassParams.time * ( 1.65 + bladeR * 0.85 ) + dot( wXZ, vec2f( 0.21, 0.15 ) ) + phaseSeed * 6.2831853 );
	let swayAmt = ( 0.14 + grassParams.windAmt * 1.15 ) * H * 0.56 * t2;
	let push = ( wd * ( 0.22 + gust * 1.05 + osc * 0.08 ) + perp * ( osc * 0.07 ) ) * swayAmt;
	pos.x += push.x;
	pos.z += push.y;
	pos.y -= length( push ) * 0.34 * t;

	var nrm = v.normal;
	let nrx = nrm.x * cy + nrm.z * sy;
	let nrz = -nrm.x * sy + nrm.z * cy;
	nrm = normalize( mix( vec3f( 0.0, 1.0, 0.0 ), normalize( vec3f( nrx, nrm.y, nrz ) ), 0.44 ) );

	// Rich natural meadow & ecotone palette synchronized with TerrainShading's MEADOW tones
	let macroPatch = grNoise( wXZ * 0.017 );
	let finePatch = grNoise( wXZ * 0.062 + vec2f( 11.7, -6.3 ) );
	let toneMix = macroPatch * 0.62 + instTint * 0.38;

	var c0 = mix( ${ S( 0.12, 0.21, 0.048 ) }, ${ S( 0.25, 0.34, 0.095 ) }, smoothstep( 0.18, 0.78, toneMix ) );
	let sunWarm = smoothstep( 0.52, 0.86, grNoise( wXZ * 0.011 + vec2f( 9.1, 4.7 ) ) * 0.7 + finePatch * 0.3 );
	c0 = mix( c0, ${ S( 0.42, 0.40, 0.145 ) }, sunWarm * 0.48 );

	// Juicy emerald-rich lakeside & riparian turf near natural freshwater soil
	let lushC = mix( ${ S( 0.09, 0.19, 0.042 ) }, ${ S( 0.20, 0.32, 0.078 ) }, instTint );
	c0 = mix( c0, lushC, lakeTurf * 0.68 );

	// Coastal dune marram grass: salt-warmed golden-straw tips with olive-green bases
	let duneC = mix( ${ S( 0.28, 0.29, 0.11 ) }, ${ S( 0.50, 0.45, 0.22 ) }, instTint );
	c0 = mix( c0, duneC, dune * ( 0.45 + 0.55 * t ) );

	c0 *= 0.82 + 0.36 * bladeR;

	v.useWorld = true;
	v.worldPos = base + pos;
	v.worldNormal = nrm;
	o.vCol = c0;
	o.vT = t;
	o.vGust = gust * clamp( grassParams.windAmt * 0.75 + 0.2, 0.0, 1.0 );
	o.vKind = kind;
`,
		surface: /* wgsl */`
	let t = in.vs.vT;
	let plume = clamp( 1.0 - abs( in.vs.vKind - 3.0 ), 0.0, 1.0 );

	// Root-to-tip botanical gradient: shaded humus-tinted base, vibrant mid-blade, warm sunlit tip
	var alb = in.vs.vCol * mix( 0.52, 1.28, pow( t, 0.82 ) );
	alb = mix( alb, alb * vec3f( 1.24, 1.18, 0.78 ), smoothstep( 0.68, 1.0, t ) * 0.42 );

	// Wild meadow seed-plume tips (warm golden-cream panicum seed heads on ~9% of tufts)
	alb = mix( alb, ${ S( 0.64, 0.57, 0.34 ) }, plume * smoothstep( 0.66, 0.94, t ) * 0.78 );

	// Travelling gusts reveal paler silvery-olive blade undersides across the meadow
	alb = mix( alb, alb * vec3f( 1.22, 1.20, 1.05 ) + vec3f( 0.008 ), in.vs.vGust * smoothstep( 0.35, 1.0, t ) * 0.55 );

	s.albedo = alb;
	s.roughness = mix( 0.74, 0.48, t );
	// Warm golden-chlorophyll backlit translucency when looking toward low sun
	s.translucency = alb * vec3f( 1.25, 1.22, 0.52 ) * smoothstep( 0.16, 1.0, t ) * 0.44;
	// Grounded root-zone self-occlusion gives dense sward crisp 3D blade depth
	s.ao = mix( 0.28, 1.0, smoothstep( 0.0, 0.76, t ) );
`,
	} );

	if ( terrainGPU && terrainGPU.sunModulationModule ) {

		mat.defines.MATERIAL_SUN_MODULATION = 1;

	}
	return mat;

}

export class GrassCover {

	constructor( { scene, data, terrainGPU, quality = 'balanced' } ) {

		this.scene = scene;
		this.data = data;
		this.tier = TIERS[ quality ] || TIERS.balanced;

		this.params = new UniformBlock( 'GrassParams', {
			camPos: [ 'vec3f', new Vector3() ],
			windDir: [ 'vec2f', new Vector2( 1, 0 ) ],
			gustOffset: [ 'vec2f', new Vector2() ],
			worldOffset: [ 'vec2f', new Vector2() ],
			time: [ 'f32', 0 ],
			windAmt: [ 'f32', 0.4 ],
			bladeH: [ 'f32', 0.72 ],
			nearR: [ 'f32', this.tier.nearRadius ],
			farR: [ 'f32', this.tier.farRadius ],
		}, { label: 'grassCover' } );
		this._gust = new Vector2();

		const sharedModule = new ShaderModule( {
			name: 'grassShared',
			deps: [ commonModule ],
			uniforms: this.params,
			uniformName: 'grassParams',
			code: GRASS_WGSL,
		} );

		// Tier 1: Near dense 7-blade curved tuft (rich close-up sward, 1 draw call)
		const nearBuilt = buildGrassTuftGeometry( {
			blades: 7, segs: 3, spread: 0.24, widthScale: 1.0, seed: 11, capacity: this.tier.nearCap,
		} );
		const nearMat = createGrassMaterial( { name: 'GrassCoverNear', sharedModule, terrainGPU, isFar: false } );
		const nearMesh = new Mesh( nearBuilt.geometry, nearMat );
		nearMesh.name = 'grassCoverNear';
		nearMesh.frustumCulled = false;
		nearMesh.castShadow = false;
		nearMesh.receiveShadow = true;
		nearMesh.staticVelocity = true;
		nearMesh.visible = false;
		nearMesh.layers.set( LAYERS.OPAQUE );
		scene.add( nearMesh );

		// Tier 2: Mid/Far lightweight 4-blade broad meadow tuft (40m..130m, 1 draw call)
		const farBuilt = buildGrassTuftGeometry( {
			blades: 4, segs: 2, spread: 0.34, widthScale: 1.85, seed: 29, capacity: this.tier.farCap,
		} );
		const farMat = createGrassMaterial( { name: 'GrassCoverFar', sharedModule, terrainGPU, isFar: true } );
		const farMesh = new Mesh( farBuilt.geometry, farMat );
		farMesh.name = 'grassCoverFar';
		farMesh.frustumCulled = false;
		farMesh.castShadow = false;
		farMesh.receiveShadow = true;
		farMesh.staticVelocity = true;
		farMesh.visible = false;
		farMesh.layers.set( LAYERS.OPAQUE );
		scene.add( farMesh );

		this.nearLayer = { ...nearBuilt, mesh: nearMesh, n: 0 };
		this.farLayer = { ...farBuilt, mesh: farMesh, n: 0 };

		this.cells = new Map();
		this.queue = [];
		this._ccx = NaN;
		this._ccz = NaN;
		this._ox = NaN;
		this._oz = NaN;
		this._dirty = true;
		this._tick = 0;

	}

	// Fast O(1) terrain window lookup at local coordinates (lx, lz)
	_sampleWindow( lx, lz ) {

		const d = this.data;
		const fx = ( lx - d.origin ) / d.texel;
		const fz = ( lz - d.origin ) / d.texel;
		const i = Math.floor( fx ), j = Math.floor( fz );
		if ( i < 1 || j < 1 || i >= d.res - 1 || j >= d.res - 1 ) return null;
		const k = j * d.res + i;
		const h = d.heightAt( lx, lz );
		if ( h < 0.16 ) return null;

		const body = d.fBody[ k ];
		if ( body >= 2 && h < 0.22 ) return null;
		if ( d.fWet[ k ] > 0 && h < 0.18 ) return null;

		const rock = d.rock[ k ];
		if ( rock > 0.56 ) return null;

		const inv2t = 1 / ( 2 * d.texel );
		const gx = ( d.heights[ k + 1 ] - d.heights[ k - 1 ] ) * inv2t;
		const gz = ( d.heights[ k + d.res ] - d.heights[ k - d.res ] ) * inv2t;
		const slope = Math.hypot( gx, gz );
		if ( slope > 0.64 ) return null;

		return {
			h,
			slope,
			rock,
			sand: d.sand[ k ] / 255,
			gully: d.gully[ k ] / 255,
			fresh: Math.max( d.fFresh[ k ], d.fSwamp[ k ] ),
		};

	}

	_sampleTuft( rx, rz, ox, oz, vx0, vz0, gxIdx, gzIdx ) {

		const s = this._sampleWindow( ox + rx, oz + rz );
		if ( ! s ) return null;

		const vx = vx0 + rx, vz = vz0 + rz;
		const j1 = hashGrid( gxIdx, gzIdx, 3 );
		const j2 = hashGrid( gxIdx, gzIdx, 4 );
		const j3 = hashGrid( gxIdx, gzIdx, 5 );
		const j4 = hashGrid( gxIdx, gzIdx, 6 );

		// Green cover mask: dense across meadows, hillsides, palm groves, and natural lake banks;
		// transitions organically into sparse coastal dune grass near ocean beaches
		const rockFade = 1 - sstep( 0.24, 0.56, s.rock );
		const slopeFade = 1 - sstep( 0.36, 0.64, s.slope );
		const greenCover = ( 1 - sstep( 0.22, 0.62, s.sand + ( j1 - 0.5 ) * 0.14 ) ) * rockFade * slopeFade;

		let scale = 0;
		let kind = 0;

		if ( greenCover > 0.04 ) {

			const clumping = 0.72 + 0.52 * vnoise2( vx * 0.055, vz * 0.055, 17 ) + 0.18 * vnoise2( vx * 0.22, vz * 0.22, 23 );
			// Slightly shorter, velvety turf right along damp lake soil edge, rising lushly into the meadow
			const bankRamp = s.fresh > 0.15 ? sstep( 0.16, 0.65, s.h ) * 0.85 + 0.28 : sstep( 0.4, 2.2, s.h );
			scale = sstep( 0.04, 0.42, greenCover ) * ( 0.64 + 0.66 * j1 ) * clumping * Math.min( 1.18, bankRamp );

			if ( s.fresh > 0.22 && s.h < 3.6 ) {

				kind = 2; // lush emerald lakeside / riparian turf

			} else if ( j4 > 0.91 && greenCover > 0.55 ) {

				kind = 3; // sunlit wild meadow seed-plume tuft

			}

		} else if ( s.sand > 0.20 && s.sand < 0.78 && s.h > 1.35 && rockFade > 0.3 && j4 < 0.16 * ( 1 - Math.abs( s.sand - 0.48 ) * 2.2 ) ) {

			// Wind-swept coastal dune marram grass clumps along upper beach berm
			kind = 1;
			scale = ( 0.72 + 0.58 * j1 ) * slopeFade;

		} else {

			return null;

		}

		if ( scale < 0.12 ) return null;
		return [ rx, s.h - 0.035 - s.slope * 0.06, rz, scale, j2, j3, kind, j4 ];

	}

	_generateCell( cx, cz ) {

		const d = this.data, t = this.tier;
		const ox = cx * GRASS_CELL - d.offsetX;
		const oz = cz * GRASS_CELL - d.offsetZ;

		// Reject cells outside terrain window or completely under water
		if ( ox + GRASS_CELL < d.origin + 4 || oz + GRASS_CELL < d.origin + 4 || ox > - d.origin - 4 || oz > - d.origin - 4 ) {

			return null; // outside current window: don't cache permanently so shifting in will generate it

		}
		let hasLand = false;
		for ( let j = 0; j <= 2 && ! hasLand; j ++ ) {

			for ( let i = 0; i <= 2; i ++ ) {

				if ( d.heightAt( ox + i * ( GRASS_CELL * 0.5 ), oz + j * ( GRASS_CELL * 0.5 ) ) > 0.16 ) {

					hasLand = true;
					break;

				}

			}

		}
		if ( ! hasLand ) return { empty: true };

		const vx0 = cx * GRASS_CELL, vz0 = cz * GRASS_CELL;
		const nearOut = [];
		const farOut = [];

		// Near dense grid
		const nNear = Math.max( 1, Math.round( GRASS_CELL / t.nearSpacing ) );
		const stepNear = GRASS_CELL / nNear;
		for ( let j = 0; j < nNear; j ++ ) {

			const gz = cz * nNear + j;
			for ( let i = 0; i < nNear; i ++ ) {

				const gx = cx * nNear + i;
				const rx = ( i + hashGrid( gx, gz, 1 ) ) * stepNear;
				const rz = ( j + hashGrid( gx, gz, 2 ) ) * stepNear;
				const rec = this._sampleTuft( rx, rz, ox, oz, vx0, vz0, gx, gz );
				if ( rec ) nearOut.push( ...rec );

			}

		}

		// Far lightweight grid
		const nFar = Math.max( 1, Math.round( GRASS_CELL / t.farSpacing ) );
		const stepFar = GRASS_CELL / nFar;
		for ( let j = 0; j < nFar; j ++ ) {

			const gz = cz * nFar + j + 90000;
			for ( let i = 0; i < nFar; i ++ ) {

				const gx = cx * nFar + i + 90000;
				const rx = ( i + hashGrid( gx, gz, 1 ) ) * stepFar;
				const rz = ( j + hashGrid( gx, gz, 2 ) ) * stepFar;
				const rec = this._sampleTuft( rx, rz, ox, oz, vx0, vz0, gx, gz );
				if ( rec ) farOut.push( ...rec );

			}

		}

		if ( ! nearOut.length && ! farOut.length ) return { empty: true };
		return {
			empty: false,
			near: nearOut.length ? new Float32Array( nearOut ) : null,
			far: farOut.length ? new Float32Array( farOut ) : null,
		};

	}

	_put( layer, src, bx, bz ) {

		if ( ! src ) return true;
		const count = src.length / GRASS_REC;
		if ( layer.n + count > layer.capacity ) return false;
		const dst = layer.data;
		const base = layer.n * GRASS_REC;
		dst.set( src, base );
		for ( let i = 0; i < count; i ++ ) {

			dst[ base + i * GRASS_REC ] += bx;
			dst[ base + i * GRASS_REC + 2 ] += bz;

		}
		layer.n += count;
		return true;

	}

	_upload( layer ) {

		layer.geometry.instanceCount = layer.n;
		layer.mesh.visible = layer.n > 0;
		if ( layer.n === 0 ) return;
		if ( Array.isArray( layer.buffer.updateRanges ) ) {

			layer.buffer.updateRanges.length = 0;
			layer.buffer.updateRanges.push( { start: 0, count: layer.n * GRASS_REC } );

		}
		layer.buffer.needsUpdate = true;

	}

	_rebuild( vx, vz ) {

		this._dirty = false;
		const d = this.data, t = this.tier;
		this.nearLayer.n = 0;
		this.farLayer.n = 0;

		const n = Math.ceil( ( t.farRadius + GRASS_CELL ) / GRASS_CELL );
		const active = [];
		for ( let dz = - n; dz <= n; dz ++ ) {

			for ( let dx = - n; dx <= n; dx ++ ) {

				const cx = this._ccx + dx, cz = this._ccz + dz;
				const cell = this.cells.get( cx + ',' + cz );
				if ( ! cell || cell.empty ) continue;
				const dist = Math.hypot( ( cx + 0.5 ) * GRASS_CELL - vx, ( cz + 0.5 ) * GRASS_CELL - vz );
				if ( dist > t.farRadius + GRASS_CELL * 0.75 ) continue;
				active.push( { cell, dist, bx: cx * GRASS_CELL - d.offsetX, bz: cz * GRASS_CELL - d.offsetZ } );

			}

		}
		active.sort( ( a, b ) => a.dist - b.dist );

		const nearCutoff = t.nearRadius + GRASS_CELL * 0.8;
		const farStart = t.nearRadius - GRASS_CELL * 1.35;

		for ( const c of active ) {

			if ( c.dist <= nearCutoff && c.cell.near ) {

				this._put( this.nearLayer, c.cell.near, c.bx, c.bz );

			}
			if ( c.dist >= farStart && c.cell.far ) {

				this._put( this.farLayer, c.cell.far, c.bx, c.bz );

			}

		}

		this._upload( this.nearLayer );
		this._upload( this.farLayer );

	}

	warm( cameraPos, budgetMs = 110 ) {

		this.update( 0, { position: cameraPos }, false, budgetMs );

	}

	update( dt, camera, shifting = false, budgetMs = 1.6 ) {

		const U = this.params.fields;
		U.camPos.value.copy( camera.position );
		const wd = G.windDir.value;
		const ws = G.windSpeed.value;
		U.windDir.value.copy( wd );
		U.windAmt.value = Math.min( 1.35, ws / 11 );
		U.time.value = G.time.value;
		const gustSpd = 0.7 * ws + 1.5;
		this._gust.x = ( this._gust.x + wd.x * gustSpd * dt ) % 10000;
		this._gust.y = ( this._gust.y + wd.y * gustSpd * dt ) % 10000;
		U.gustOffset.value.copy( this._gust );
		U.worldOffset.value.set( this.data.offsetX, this.data.offsetZ );

		if ( shifting ) return;

		// Hide grass cleanly when flying very high above the island in free-look mode
		const groundH = Math.max( 0, this.data.heightAt( camera.position.x, camera.position.z ) );
		if ( camera.position.y - groundH > this.tier.farRadius + 30 ) {

			this.nearLayer.mesh.visible = false;
			this.farLayer.mesh.visible = false;
			return;

		}

		const d = this.data, t = this.tier;
		const vx = camera.position.x + d.offsetX;
		const vz = camera.position.z + d.offsetZ;
		const ccx = Math.floor( vx / GRASS_CELL );
		const ccz = Math.floor( vz / GRASS_CELL );
		const offsetMoved = d.offsetX !== this._ox || d.offsetZ !== this._oz;

		if ( ccx !== this._ccx || ccz !== this._ccz || offsetMoved ) {

			this._ccx = ccx;
			this._ccz = ccz;
			this._ox = d.offsetX;
			this._oz = d.offsetZ;
			this._dirty = true;

			const n = Math.ceil( ( t.farRadius + GRASS_CELL ) / GRASS_CELL );
			this.queue.length = 0;
			for ( let dz = - n; dz <= n; dz ++ ) {

				for ( let dx = - n; dx <= n; dx ++ ) {

					if ( Math.hypot( dx, dz ) * GRASS_CELL > t.farRadius + GRASS_CELL ) continue;
					const key = ( ccx + dx ) + ',' + ( ccz + dz );
					if ( ! this.cells.has( key ) ) this.queue.push( [ ccx + dx, ccz + dz, dx * dx + dz * dz ] );

				}

			}
			this.queue.sort( ( a, b ) => a[ 2 ] - b[ 2 ] );

			if ( this.cells.size > 1100 ) {

				for ( const key of this.cells.keys() ) {

					const [ x, z ] = key.split( ',' ).map( Number );
					if ( Math.abs( x - ccx ) > n + 5 || Math.abs( z - ccz ) > n + 5 ) this.cells.delete( key );

				}

			}

		}

		const t0 = performance.now();
		while ( this.queue.length && performance.now() - t0 < budgetMs ) {

			const [ cx, cz ] = this.queue.shift();
			const cell = this._generateCell( cx, cz );
			if ( cell ) {

				this.cells.set( cx + ',' + cz, cell );
				if ( ! cell.empty ) this._dirty = true;

			}

		}

		this._tick = ( this._tick + 1 ) & 3;
		if ( this._dirty && ( ! this.queue.length || this._tick === 1 || offsetMoved ) ) {

			this._rebuild( vx, vz );

		} else {

			this.nearLayer.mesh.visible = this.nearLayer.n > 0;
			this.farLayer.mesh.visible = this.farLayer.n > 0;

		}

	}

}
