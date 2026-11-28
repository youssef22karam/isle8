import { Vector2, Vector3, Euler, Quaternion, Color, Mesh } from '../engine/index.js';
import { ShaderModule, UniformBlock, Material, commonModule } from '../engine/webgpu.js';
import { G } from '../core/Globals.js';
import { LAYERS } from '../core/SceneRenderer.js';
import { Noise2D } from '../util/Noise.js';
import { sampleIslandField, sampleIslandCode, seaDistance } from '../islands/IslandGen.js';
import {
	mulberry32, createPalmFrondTexture, createFernFrondTexture, createLeafClusterTexture, leanTree,
} from './FloraTextures.js';
import {
	FLORA_RECORD, createInstancedFlora, palmLeanOf,
	buildPalm, buildTreeFern, buildBroadleaf, buildShrub, buildFern, buildCalamites, buildSedge, buildCoconut,
} from './FloraGeometry.js';

const TAU = Math.PI * 2;
const MACRO_CELL = 64; // m, canopy cell (palms, treeferns, broadleafs)
const MICRO_CELL = 24; // m, understory cell (shrubs, ferns, sedges, calamites, coconuts)

const sstep = ( a, b, x ) => {

	const t = Math.min( 1, Math.max( 0, ( x - a ) / ( b - a ) ) );
	return t * t * ( 3 - 2 * t );

};

function hashCell( cx, cz, salt ) {

	let h = ( Math.imul( cx | 0, 73856093 ) ^ Math.imul( cz | 0, 19349663 ) ^ Math.imul( salt | 0, 83492791 ) ) >>> 0;
	h = Math.imul( h ^ ( h >>> 15 ), 2246822507 );
	h = Math.imul( h ^ ( h >>> 13 ), 3266489909 );
	return ( h ^ ( h >>> 16 ) ) >>> 0;

}

const TIERS = {
	high: {
		macroRadius: 880, nearTree: 185, microRadius: 195, nearUnder: 72, density: 1.0,
		cap: { palmNear: 900, palmFar: 4200, treefernNear: 500, treefernFar: 2200, broadleafNear: 700, broadleafFar: 3400, shrubNear: 1800, shrubFar: 4200, fernNear: 2600, fernFar: 4600, sedgeNear: 2400, sedgeFar: 4500, calamites: 1600, coconut: 1200 },
	},
	balanced: {
		macroRadius: 760, nearTree: 155, microRadius: 165, nearUnder: 58, density: 0.88,
		cap: { palmNear: 700, palmFar: 3200, treefernNear: 380, treefernFar: 1700, broadleafNear: 520, broadleafFar: 2600, shrubNear: 1400, shrubFar: 3200, fernNear: 2000, fernFar: 3500, sedgeNear: 1800, sedgeFar: 3400, calamites: 1200, coconut: 900 },
	},
	light: {
		macroRadius: 540, nearTree: 120, microRadius: 118, nearUnder: 44, density: 0.68,
		cap: { palmNear: 420, palmFar: 1900, treefernNear: 240, treefernFar: 1000, broadleafNear: 320, broadleafFar: 1500, shrubNear: 800, shrubFar: 1900, fernNear: 1100, fernFar: 2000, sedgeNear: 1000, sedgeFar: 2000, calamites: 700, coconut: 500 },
	},
};

const FLORA_WGSL = /* wgsl */`
fn floraQuatRotate( q: vec4f, v: vec3f ) -> vec3f {
	let t = 2.0 * cross( q.xyz, v );
	return v + q.w * t + cross( q.xyz, t );
}

fn floraHash21( p: vec2f ) -> f32 {
	var p3 = fract( vec3f( p.xyx ) * 0.1031 );
	p3 += dot( p3, p3.yzx + 33.33 );
	return fract( ( p3.x + p3.y ) * p3.z );
}

fn floraVnoise( p: vec2f ) -> f32 {
	let i = floor( p );
	let f = fract( p );
	let u = f * f * ( 3.0 - 2.0 * f );
	let a = floraHash21( i );
	let b = floraHash21( i + vec2f( 1.0, 0.0 ) );
	let c = floraHash21( i + vec2f( 0.0, 1.0 ) );
	let d = floraHash21( i + vec2f( 1.0, 1.0 ) );
	return mix( mix( a, b, u.x ), mix( c, d, u.x ), u.y );
}
`;

function createFloraMaterial( { name, mapTex, sharedModule, terrainGPU, fadeDist } ) {

	const hasMap = !! mapTex;
	const bindings = hasMap ? { floraTex: { texture: mapTex } } : {};
	const texModule = hasMap ? new ShaderModule( {
		name: name + 'Tex',
		deps: [ commonModule ],
		bindings,
		code: `fn sampleFloraMap( uv: vec2f, gx: vec2f, gy: vec2f ) -> vec4f { return textureSampleGrad( floraTex, smpLinearClamp, clamp( uv, vec2f( 0.004 ), vec2f( 0.996 ) ), gx, gy ); }`,
	} ) : null;

	const modules = [ sharedModule ];
	if ( texModule ) modules.push( texModule );
	if ( terrainGPU && terrainGPU.sunModulationModule ) modules.push( terrainGPU.sunModulationModule );

	const mat = new Material( {
		name,
		side: 'double',
		vertexColors: true,
		roughness: 0.72,
		alphaTest: hasMap ? 0.36 : 0,
		modules,
		uniforms: {
			fadeDist: [ 'f32', fadeDist ],
		},
		attributes: {
			aFlora: 'vec4f',
			aPosScale: 'vec4f',
			aQuat: 'vec4f',
			aColorScale: 'vec4f',
		},
		varyings: {
			vTint: 'vec3f',
			vLift: 'f32',
			vIsBark: 'f32',
		},
		vertex: /* wgsl */`
	let root = v.aPosScale.xyz;
	let scaleY = v.aPosScale.w;
	let scaleXZ = v.aColorScale.w;
	let dist = distance( floraParams.camPos, root );
	let fade = 1.0 - smoothstep( mat.fadeDist * 0.80, mat.fadeDist, dist );
	if ( fade <= 0.002 ) {
		v.useWorld = true;
		v.worldPos = vec3f( root.x, -9999.0, root.z );
		v.worldNormal = vec3f( 0.0, 1.0, 0.0 );
		o.vTint = vec3f( 0.0 );
		o.vLift = 0.0;
		o.vIsBark = 1.0;
		return;
	}

	let scale = vec3f( scaleXZ, scaleY, scaleXZ ) * fade;
	var localP = v.position * scale;
	var worldP = root + floraQuatRotate( v.aQuat, localP );
	var worldN = normalize( floraQuatRotate( v.aQuat, v.normal / max( scale, vec3f( 1e-4 ) ) ) );

	// Billboard leaf cards (aFlora.z = cardSize > 0) using uniform camera basis so shadow & main passes match
	let cardSize = v.aFlora.z * scaleXZ;
	if ( cardSize > 0.0005 ) {
		worldP += ( floraParams.camRight * v.aFlora.x + floraParams.camUp * v.aFlora.y ) * cardSize;
	}

	// Travelling trade-wind gust + harmonic frond/crown sway (never depends on camera angle)
	let swayWeight = v.aFlora.w;
	if ( swayWeight > 0.0001 ) {
		let worldCoord = root.xz + floraParams.worldOffset;
		let gust = floraVnoise( worldCoord * 0.032 - floraParams.gustOffset * 0.045 );
		let phase = floraParams.time * ( 1.55 + floraParams.windAmt * 0.7 ) + dot( worldCoord, vec2f( 0.19, 0.13 ) ) + localP.x * 0.65;
		let flutter = sin( phase * 2.1 + localP.z * 1.4 ) * 0.25;
		let amp = ( 0.35 + floraParams.windAmt * 1.35 ) * swayWeight * scaleY;
		let wd = floraParams.windDir;
		let perp = vec2f( -wd.y, wd.x );
		let dispXZ = ( wd * ( 0.42 + gust * 1.05 + sin( phase ) * 0.35 ) + perp * ( cos( phase * 0.83 ) * 0.22 + flutter ) ) * amp;
		worldP.x += dispXZ.x;
		worldP.z += dispXZ.y;
		worldP.y -= length( dispXZ ) * 0.22;
	}

	let isBark = select( 0.0, 1.0, v.uv.x > 1.5 );
	${ hasMap ? `
	let barkVar = mix( vec3f( 0.82, 0.80, 0.76 ), vec3f( 1.16, 1.12, 1.06 ), clamp( dot( v.aColorScale.rgb, vec3f( 0.3, 0.55, 0.15 ) ) * 1.4, 0.0, 1.0 ) );
	let instMul = mix( v.aColorScale.rgb * 1.55, barkVar, isBark );` : `
	let instMul = v.aColorScale.rgb;` }

	v.useWorld = true;
	v.worldPos = worldP;
	v.worldNormal = worldN;
	o.vTint = v.color.rgb * instMul;
	o.vLift = max( worldP.y - root.y, 0.0 );
	o.vIsBark = isBark;
`,
		surface: /* wgsl */`
	var alb = in.vs.vTint;
	var rough = 0.76;
	var trans = vec3f( 0.0 );
	var ao = mix( 0.62, 1.0, smoothstep( 0.0, 1.4, in.vs.vLift ) );
	${ hasMap ? `
	let uvGx = dpdx( in.uv );
	let uvGy = dpdy( in.uv );
	if ( in.vs.vIsBark < 0.5 ) {
		let tex = sampleFloraMap( in.uv, uvGx, uvGy );
		s.alpha = tex.a;
		alb = alb * tex.rgb * 1.38;
		rough = 0.54;
		// Warm golden-emerald chlorophyll translucency when palm fronds & fern pinnae catch the sun
		trans = alb * vec3f( 1.18, 1.24, 0.48 ) * 0.36;
		ao = mix( 0.72, 1.0, smoothstep( 0.1, 2.2, in.vs.vLift ) );
	} else {
		s.alpha = 1.0;
		// Ringed coconut palm bark / fibrous stem grain along v.uv.y
		let ring = sin( in.uv.y * 155.0 + sin( in.uv.x * 9.0 ) * 1.2 ) * 0.08 + 0.96;
		alb = alb * ring;
		rough = 0.86;
	}` : `
	s.alpha = 1.0;
	if ( in.uv.y > 0.02 ) {
		rough = 0.58;
		trans = alb * vec3f( 1.15, 1.2, 0.45 ) * ( 0.18 + 0.22 * in.uv.y );
		ao = mix( 0.45, 1.0, smoothstep( 0.0, 0.75, in.uv.y ) );
	}` }
	s.albedo = alb;
	s.roughness = rough;
	s.translucency = trans;
	s.ao = ao;
`,
	} );
	if ( terrainGPU && terrainGPU.sunModulationModule ) {

		mat.defines.MATERIAL_SUN_MODULATION = 1;

	}
	return mat;

}

export class IslandFlora {

	constructor( { scene, data, terrainGPU, quality = 'balanced', spawnPos = null } ) {

		this.scene = scene;
		this.data = data;
		this.terrainGPU = terrainGPU;
		this.tier = TIERS[ quality ] || TIERS.balanced;
		this.spawnVirtual = spawnPos ? { x: spawnPos.x + data.offsetX, z: spawnPos.z + data.offsetZ } : null;

		this._noiseA = new Noise2D( ( data.seed ^ 0x1f35a9c1 ) >>> 0 );
		this._noiseB = new Noise2D( ( data.seed ^ 0x7a92c4e3 ) >>> 0 );

		// Shared uniform block for wind sway & leaf-card camera basis
		this.params = new UniformBlock( 'FloraParams', {
			camPos: [ 'vec3f', new Vector3() ],
			camRight: [ 'vec3f', new Vector3( 1, 0, 0 ) ],
			camUp: [ 'vec3f', new Vector3( 0, 1, 0 ) ],
			windDir: [ 'vec2f', new Vector2( 1, 0 ) ],
			gustOffset: [ 'vec2f', new Vector2() ],
			worldOffset: [ 'vec2f', new Vector2() ],
			time: [ 'f32', 0 ],
			windAmt: [ 'f32', 0.4 ],
		}, { label: 'flora' } );
		this._gust = new Vector2();

		this.sharedModule = new ShaderModule( {
			name: 'floraShared',
			deps: [ commonModule ],
			uniforms: this.params,
			uniformName: 'floraParams',
			code: FLORA_WGSL,
		} );

		// Build island29 procedural botanical textures
		const frondTex = createPalmFrondTexture();
		const fernTex = createFernFrondTexture();
		const leafTex = createLeafClusterTexture();

		// Materials
		const t = this.tier;
		const palmMat = createFloraMaterial( { name: 'FloraPalm', mapTex: frondTex, sharedModule: this.sharedModule, terrainGPU, fadeDist: t.macroRadius } );
		const treeFernMat = createFloraMaterial( { name: 'FloraTreeFern', mapTex: fernTex, sharedModule: this.sharedModule, terrainGPU, fadeDist: t.macroRadius * 0.9 } );
		const broadleafMat = createFloraMaterial( { name: 'FloraBroadleaf', mapTex: leafTex, sharedModule: this.sharedModule, terrainGPU, fadeDist: t.macroRadius } );
		const shrubMat = createFloraMaterial( { name: 'FloraShrub', mapTex: leafTex, sharedModule: this.sharedModule, terrainGPU, fadeDist: t.microRadius } );
		const fernMat = createFloraMaterial( { name: 'FloraFern', mapTex: fernTex, sharedModule: this.sharedModule, terrainGPU, fadeDist: t.microRadius * 0.92 } );
		const solidUnderMat = createFloraMaterial( { name: 'FloraSolidUnder', mapTex: null, sharedModule: this.sharedModule, terrainGPU, fadeDist: t.microRadius } );

		// Build island29 procedural species variants (near + far LOD)
		this.layers = {};
		const addLayer = ( key, builder, cap, mat, castShadow ) => {

			const inst = createInstancedFlora( builder, cap );
			const mesh = new Mesh( inst.geometry, mat );
			mesh.name = 'flora ' + key;
			mesh.frustumCulled = false;
			mesh.castShadow = castShadow;
			mesh.receiveShadow = true;
			mesh.staticVelocity = true;
			mesh.visible = false;
			mesh.layers.set( LAYERS.OPAQUE );
			scene.add( mesh );
			this.layers[ key ] = { ...inst, mesh, n: 0 };

		};

		const c = t.cap;
		const palmSeeds = [ 211, 264, 317, 358 ];
		this.palmLeans = palmSeeds.map( palmLeanOf );
		palmSeeds.forEach( ( seed, i ) => {

			addLayer( 'palmNear' + i, buildPalm( seed, false ), Math.ceil( c.palmNear / 4 ), palmMat, true );
			addLayer( 'palmFar' + i, buildPalm( seed, true ), Math.ceil( c.palmFar / 4 ), palmMat, false );

		} );

		const tfSeeds = [ 1402, 1419, 1438 ];
		tfSeeds.forEach( ( seed, i ) => {

			addLayer( 'tfNear' + i, buildTreeFern( seed, false ), Math.ceil( c.treefernNear / 3 ), treeFernMat, true );
			addLayer( 'tfFar' + i, buildTreeFern( seed, true ), Math.ceil( c.treefernFar / 3 ), treeFernMat, false );

		} );

		const blSeeds = [ 101, 138, 175 ];
		blSeeds.forEach( ( seed, i ) => {

			addLayer( 'blNear' + i, buildBroadleaf( seed, false ), Math.ceil( c.broadleafNear / 3 ), broadleafMat, true );
			addLayer( 'blFar' + i, buildBroadleaf( seed, true ), Math.ceil( c.broadleafFar / 3 ), broadleafMat, false );

		} );

		const shrubSeeds = [ 601, 614, 627 ];
		shrubSeeds.forEach( ( seed, i ) => {

			addLayer( 'shrubNear' + i, buildShrub( seed, false ), Math.ceil( c.shrubNear / 3 ), shrubMat, true );
			addLayer( 'shrubFar' + i, buildShrub( seed, true ), Math.ceil( c.shrubFar / 3 ), shrubMat, false );

		} );

		const fernSeeds = [ 701, 712, 733 ];
		fernSeeds.forEach( ( seed, i ) => {

			addLayer( 'fernNear' + i, buildFern( seed, false ), Math.ceil( c.fernNear / 3 ), fernMat, false );
			addLayer( 'fernFar' + i, buildFern( seed, true ), Math.ceil( c.fernFar / 3 ), fernMat, false );

		} );

		const sedgeSeeds = [ 861, 879 ];
		sedgeSeeds.forEach( ( seed, i ) => {

			addLayer( 'sedgeNear' + i, buildSedge( seed, false ), Math.ceil( c.sedgeNear / 2 ), solidUnderMat, false );
			addLayer( 'sedgeFar' + i, buildSedge( seed, true ), Math.ceil( c.sedgeFar / 2 ), solidUnderMat, false );

		} );

		addLayer( 'calamites0', buildCalamites( 1501, false ), Math.ceil( c.calamites / 2 ), solidUnderMat, false );
		addLayer( 'calamites1', buildCalamites( 1523, true ), Math.ceil( c.calamites / 2 ), solidUnderMat, false );
		addLayer( 'coconut0', buildCoconut( 5501 ), c.coconut, solidUnderMat, false );

		this.macroCells = new Map();
		this.microCells = new Map();
		this.macroQueue = [];
		this.microQueue = [];
		this._macroCX = NaN;
		this._macroCZ = NaN;
		this._microCX = NaN;
		this._microCZ = NaN;
		this._ox = NaN;
		this._oz = NaN;
		this._macroDirty = true;
		this._microDirty = true;
		this._tick = 0;

		// Reusable math temps for cell generation
		this._euler = new Euler();
		this._quat = new Quaternion();
		this._color = new Color();

	}

	// Sample island ecology at virtual coordinates (vx, vz)
	_sampleSite( vx, vz ) {

		const data = this.data;
		const desc = data.descriptorAt( vx, vz );
		if ( ! desc ) return null;
		const grid = data.gridFor( desc );
		if ( ! grid ) return null;
		const lx = vx - desc.cx, lz = vz - desc.cz;
		const edge = desc.half - Math.max( Math.abs( lx ), Math.abs( lz ) );
		if ( edge < 25 ) return null;

		const h = data.worldHeightAt( vx, vz );
		if ( h < 0.14 ) return null;

		const wet = sampleIslandCode( grid, grid.wet, lx, lz );
		const body = sampleIslandCode( grid, grid.body, lx, lz );
		if ( ( body >= 2 && h < 0.18 ) || ( wet && h < 0.16 ) ) return null;

		const hX1 = data.worldHeightAt( vx + 2.5, vz ), hX0 = data.worldHeightAt( vx - 2.5, vz );
		const hZ1 = data.worldHeightAt( vx, vz + 2.5 ), hZ0 = data.worldHeightAt( vx, vz - 2.5 );
		const gx = ( hX1 - hX0 ) / 5, gz = ( hZ1 - hZ0 ) / 5;
		const slope = Math.hypot( gx, gz );
		if ( slope > 0.72 ) return null;

		const fresh = sampleIslandField( grid, grid.fresh, lx, lz );
		const swamp = sampleIslandField( grid, grid.swamp, lx, lz );
		const sDist = sampleIslandField( grid, seaDistance( grid ), lx, lz );
		const plain = grid.plain ? sampleIslandField( grid, grid.plain, lx, lz ) : 0.4;
		const dirX = grid.dirX ? sampleIslandField( grid, grid.dirX, lx, lz ) : gx;
		const dirZ = grid.dirZ ? sampleIslandField( grid, grid.dirZ, lx, lz ) : gz;

		return { grid, lx, lz, h, gx, gz, slope, fresh, swamp, seaDist: sDist, plain, dirX, dirZ };

	}

	_pushRec( list, rx, y, rz, scaleY, scaleXZ, q, r, g, b ) {

		list.push( rx, y, rz, scaleY, q.x, q.y, q.z, q.w, r, g, b, scaleXZ );

	}

	_generateMacroCell( cx, cz ) {

		const rand = mulberry32( hashCell( cx, cz, 0x91a7 ) );
		const vx0 = cx * MACRO_CELL, vz0 = cz * MACRO_CELL;
		const qDensity = this.tier.density;

		// Quick 5-point dry-land check
		let hasLand = false;
		for ( const [ ox, oz ] of [ [ 0.5, 0.5 ], [ 0.15, 0.15 ], [ 0.85, 0.15 ], [ 0.15, 0.85 ], [ 0.85, 0.85 ] ] ) {

			if ( this.data.worldHeightAt( vx0 + ox * MACRO_CELL, vz0 + oz * MACRO_CELL ) > 0.2 ) {

				hasLand = true;
				break;

			}

		}
		if ( ! hasLand ) return { empty: true };

		const out = {
			palm0: [], palm1: [], palm2: [], palm3: [],
			tf0: [], tf1: [], tf2: [],
			bl0: [], bl1: [], bl2: [],
			coconuts: [], // saved for micro cells or nearby coconut drop
		};
		let any = false;
		const STEP = 8.2; // jittered candidate lattice (m)

		for ( let gz = 0; gz < MACRO_CELL - 1e-4; gz += STEP ) {

			for ( let gx = 0; gx < MACRO_CELL - 1e-4; gx += STEP ) {

				const rx = gx + rand() * STEP;
				const rz = gz + rand() * STEP;
				const vx = vx0 + rx, vz = vz0 + rz;

				if ( this.spawnVirtual && Math.hypot( vx - this.spawnVirtual.x, vz - this.spawnVirtual.z ) < 4.5 ) continue;

				const s = this._sampleSite( vx, vz );
				if ( ! s ) continue;

				const grove = 0.5 + 0.88 * this._noiseA.fbm( vx * 0.0055, vz * 0.0055, 3 );
				const clearing = 0.5 + 0.88 * this._noiseB.fbm( vx * 0.013 + 7.1, vz * 0.013 - 4.3, 2 );

				// Ecological weights across the island:
				// 1) Palm trees: rich groves along back-beaches, coastal plains, lagoons, lake shores, and sunny inland hills!
				const coastPalm = sstep( 0.95, 2.2, s.h ) * ( 1 - sstep( 70, 460, s.seaDist ) ) * ( 1 - sstep( 0.36, 0.58, s.slope ) );
				const lakePalm = Math.max( s.fresh, s.swamp * 0.8 ) * sstep( 0.22, 1.2, s.h ) * ( 1 - sstep( 16, 42, s.h ) ) * ( 1 - sstep( 0.34, 0.54, s.slope ) );
				const inlandPalm = sstep( 1.6, 5.5, s.h ) * ( 1 - sstep( 65, 125, s.h ) ) * ( 1 - sstep( 0.32, 0.54, s.slope ) ) * sstep( 0.30, 0.68, grove );
				const pPalm = Math.max( coastPalm * 0.54, lakePalm * 0.46, inlandPalm * 0.34 ) * ( 0.42 + 0.78 * sstep( 0.22, 0.72, clearing ) ) * qDensity;

				// 2) Tree ferns: humid valleys, lake & river margins, wetland borders, shaded jungle slopes
				const humid = Math.max( s.fresh * 0.95, s.swamp * 1.1, sstep( 8, 28, s.h ) * sstep( 0.36, 0.72, grove ) * 0.75 );
				const pTreeFern = humid * sstep( 0.22, 1.1, s.h ) * ( 1 - sstep( 90, 155, s.h ) ) * ( 1 - sstep( 0.38, 0.62, s.slope ) ) * 0.26 * qDensity;

				// 3) Tropical broadleaf canopy: upland groves, gullies, inland forest pockets (leaving open sunlit meadows!)
				const forestBand = sstep( 4.0, 14.0, s.h ) * ( 1 - sstep( 145, 230, s.h ) ) * sstep( 0.42, 0.74, grove ) * sstep( 0.32, 0.70, clearing );
				const riparianTree = s.fresh * sstep( 1.1, 3.2, s.h ) * 0.34;
				const pBroad = Math.max( forestBand * 0.34, riparianTree * 0.24 ) * ( 1 - sstep( 0.36, 0.60, s.slope ) ) * qDensity;

				const roll = rand();
				if ( roll < pPalm ) {

					const variant = ( rand() * 4 ) | 0;
					const leanInfo = this.palmLeans[ variant ];
					const seaYaw = Math.atan2( - s.dirZ, - s.dirX ) + ( rand() - 0.5 ) * 1.35;
					const scale = 0.84 + rand() * 0.52;
					this._euler.set( ( rand() - 0.5 ) * 0.08, leanInfo.a - seaYaw, ( rand() - 0.5 ) * 0.08 );
					this._quat.setFromEuler( this._euler );
					leanTree( s.grid.world, 'palm', s.lx, s.lz, this._quat );
					this._color.setHSL( 0.23 + rand() * 0.035, 0.44, 0.42 + rand() * 0.08 );
					this._pushRec(
						out[ 'palm' + variant ],
						rx, s.h - 0.18, rz,
						scale * ( 0.88 + rand() * 0.26 ), scale,
						this._quat, this._color.r, this._color.g, this._color.b
					);
					any = true;

				} else if ( roll < pPalm + pTreeFern ) {

					const variant = ( rand() * 3 ) | 0;
					const scale = 0.74 + rand() * 0.58;
					this._euler.set( ( rand() - 0.5 ) * 0.06, rand() * TAU, ( rand() - 0.5 ) * 0.06 );
					this._quat.setFromEuler( this._euler );
					leanTree( s.grid.world, 'treefern', s.lx, s.lz, this._quat );
					this._color.setHSL( 0.24 + rand() * 0.03, 0.42, 0.40 + rand() * 0.08 );
					this._pushRec(
						out[ 'tf' + variant ],
						rx, s.h - 0.14, rz,
						scale * ( 0.9 + rand() * 0.22 ), scale,
						this._quat, this._color.r, this._color.g, this._color.b
					);
					any = true;

				} else if ( roll < pPalm + pTreeFern + pBroad ) {

					const variant = ( rand() * 3 ) | 0;
					const scale = 0.72 + Math.pow( rand(), 0.85 ) * 0.68;
					this._euler.set( ( rand() - 0.5 ) * 0.06, rand() * TAU, ( rand() - 0.5 ) * 0.06 );
					this._quat.setFromEuler( this._euler );
					leanTree( s.grid.world, 'broadleaf', s.lx, s.lz, this._quat );
					this._color.setHSL( 0.25 + rand() * 0.045, 0.36 + rand() * 0.12, 0.34 + rand() * 0.12 );
					this._pushRec(
						out[ 'bl' + variant ],
						rx, s.h - 0.22, rz,
						scale * ( 0.88 + rand() * 0.24 ), scale,
						this._quat, this._color.r, this._color.g, this._color.b
					);
					any = true;

				}

			}

		}

		if ( ! any ) return { empty: true };
		const packed = { empty: false };
		for ( const k in out ) {

			packed[ k ] = out[ k ].length ? new Float32Array( out[ k ] ) : null;

		}
		return packed;

	}

	_generateMicroCell( cx, cz ) {

		const rand = mulberry32( hashCell( cx, cz, 0x5c3d ) );
		const vx0 = cx * MICRO_CELL, vz0 = cz * MICRO_CELL;
		const qDensity = this.tier.density;

		let hasLand = false;
		for ( const [ ox, oz ] of [ [ 0.5, 0.5 ], [ 0.15, 0.15 ], [ 0.85, 0.85 ] ] ) {

			if ( this.data.worldHeightAt( vx0 + ox * MICRO_CELL, vz0 + oz * MICRO_CELL ) > 0.14 ) {

				hasLand = true;
				break;

			}

		}
		if ( ! hasLand ) return { empty: true };

		const out = {
			shrub0: [], shrub1: [], shrub2: [],
			fern0: [], fern1: [], fern2: [],
			sedge0: [], sedge1: [],
			calamites0: [], calamites1: [],
			coconut0: [],
		};
		let any = false;
		const STEP = 2.75; // rich natural understory & ground-plant lattice

		for ( let gz = 0; gz < MICRO_CELL - 1e-4; gz += STEP ) {

			for ( let gx = 0; gx < MICRO_CELL - 1e-4; gx += STEP ) {

				const rx = gx + rand() * STEP;
				const rz = gz + rand() * STEP;
				const vx = vx0 + rx, vz = vz0 + rz;

				const s = this._sampleSite( vx, vz );
				if ( ! s ) continue;

				// Avoid bare tidal beach swash zone: only start coastal plants on upper back-beach / dune edge
				const isCoastalBeach = s.seaDist < 55 && s.fresh < 0.15 && s.swamp < 0.15;
				if ( isCoastalBeach && s.h < 1.50 ) continue;

				const patch = 0.5 + 0.88 * this._noiseA.fbm( vx * 0.024 - 3.7, vz * 0.024 + 5.9, 2 );
				const micro = 0.5 + 0.88 * this._noiseB.fbm( vx * 0.055 + 1.9, vz * 0.055 - 8.2, 2 );
				const wetBank = Math.max( s.fresh, s.swamp );

				// Riparian / lakeside calamites & sedges right on the natural lake & marsh soil!
				const pCalamites = wetBank > 0.22 && s.h < 2.4 && s.slope < 0.38
					? wetBank * sstep( 0.32, 0.72, patch ) * 0.26 * qDensity
					: 0;

				const pSedge = (
					( wetBank > 0.12 && s.h < 3.8 ? 0.38 * wetBank : 0 ) +
					( isCoastalBeach && s.h >= 1.50 && s.h < 4.8 ? 0.26 : 0 ) +
					( s.h > 0.5 && s.slope < 0.46 ? 0.20 * sstep( 0.30, 0.70, micro ) : 0 )
				) * qDensity;

				const pFern = (
					( wetBank > 0.15 && s.h > 0.28 ? 0.32 * wetBank : 0 ) +
					( s.h > 1.8 && ! isCoastalBeach ? 0.28 * sstep( 0.32, 0.72, patch ) : 0 )
				) * ( 1 - sstep( 0.48, 0.68, s.slope ) ) * qDensity;

				const pShrub = (
					sstep( 1.4, 3.2, s.h ) * ( 1 - sstep( 0.42, 0.64, s.slope ) ) * sstep( 0.34, 0.72, patch * 0.65 + micro * 0.35 ) * 0.24 +
					( wetBank > 0.18 && s.h > 0.65 && s.h < 4.8 ? 0.14 * wetBank : 0 )
				) * qDensity;

				const pCoconut = ! isCoastalBeach && s.seaDist < 340 && s.h > 1.6 && s.h < 28 && s.slope < 0.28 && patch > 0.58
					? 0.035 * qDensity
					: 0;

				const roll = rand();
				if ( roll < pCalamites ) {

					const v = rand() < 0.5 ? 0 : 1;
					const sc = 0.78 + rand() * 0.55;
					this._euler.set( ( rand() - 0.5 ) * 0.06, rand() * TAU, ( rand() - 0.5 ) * 0.06 );
					this._quat.setFromEuler( this._euler );
					this._color.setHSL( 0.23 + rand() * 0.03, 0.42, 0.42 + rand() * 0.08 );
					this._pushRec( out[ 'calamites' + v ], rx, s.h - 0.05, rz, sc * ( 0.88 + rand() * 0.25 ), sc, this._quat, this._color.r, this._color.g, this._color.b );
					any = true;

				} else if ( roll < pCalamites + pShrub ) {

					const v = ( rand() * 3 ) | 0;
					const sc = 0.55 + rand() * 0.72;
					this._euler.set( ( rand() - 0.5 ) * 0.1, rand() * TAU, ( rand() - 0.5 ) * 0.1 );
					this._quat.setFromEuler( this._euler );
					this._color.setHSL( 0.22 + rand() * 0.05, 0.36 + rand() * 0.10, 0.38 + rand() * 0.10 );
					this._pushRec( out[ 'shrub' + v ], rx, s.h - 0.08, rz, sc * ( 0.86 + rand() * 0.28 ), sc, this._quat, this._color.r, this._color.g, this._color.b );
					any = true;

				} else if ( roll < pCalamites + pShrub + pFern ) {

					const v = ( rand() * 3 ) | 0;
					const sc = 0.62 + rand() * 0.58;
					this._euler.set( ( rand() - 0.5 ) * 0.1, rand() * TAU, ( rand() - 0.5 ) * 0.1 );
					this._quat.setFromEuler( this._euler );
					this._color.setHSL( 0.24 + rand() * 0.04, 0.42, 0.40 + rand() * 0.09 );
					this._pushRec( out[ 'fern' + v ], rx, s.h - 0.04, rz, sc * ( 0.88 + rand() * 0.24 ), sc, this._quat, this._color.r, this._color.g, this._color.b );
					any = true;

				} else if ( roll < pCalamites + pShrub + pFern + pSedge ) {

					const v = rand() < 0.5 ? 0 : 1;
					const sc = 0.68 + rand() * 0.54;
					this._euler.set( ( rand() - 0.5 ) * 0.08, rand() * TAU, ( rand() - 0.5 ) * 0.08 );
					this._quat.setFromEuler( this._euler );
					const coastalStraw = isCoastalBeach ? 0.06 : 0;
					this._color.setHSL( 0.23 - coastalStraw + rand() * 0.04, 0.38, 0.42 + rand() * 0.1 );
					this._pushRec( out[ 'sedge' + v ], rx, s.h - 0.03, rz, sc * ( 0.85 + rand() * 0.3 ), sc, this._quat, this._color.r, this._color.g, this._color.b );
					any = true;

				} else if ( roll < pCalamites + pShrub + pFern + pSedge + pCoconut ) {

					const sc = 0.82 + rand() * 0.38;
					this._euler.set( ( rand() - 0.5 ) * 0.6, rand() * TAU, ( rand() - 0.5 ) * 0.6 );
					this._quat.setFromEuler( this._euler );
					const greenNut = rand() < 0.32;
					const r = greenNut ? 0.15 : 0.18, g = greenNut ? 0.22 : 0.13, b = greenNut ? 0.06 : 0.075;
					this._pushRec( out.coconut0, rx, s.h - 0.02, rz, sc, sc, this._quat, r, g, b );
					any = true;

				}

			}

		}

		if ( ! any ) return { empty: true };
		const packed = { empty: false };
		for ( const k in out ) {

			packed[ k ] = out[ k ].length ? new Float32Array( out[ k ] ) : null;

		}
		return packed;

	}

	_put( layer, src, bx, bz ) {

		if ( ! src || ! layer ) return true;
		const count = src.length / FLORA_RECORD;
		if ( layer.n + count > layer.capacity ) return false;
		const dst = layer.data;
		const base = layer.n * FLORA_RECORD;
		dst.set( src, base );
		for ( let i = 0; i < count; i ++ ) {

			dst[ base + i * FLORA_RECORD ] += bx;
			dst[ base + i * FLORA_RECORD + 2 ] += bz;

		}
		layer.n += count;
		return true;

	}

	_uploadLayer( layer ) {

		layer.geometry.instanceCount = layer.n;
		layer.mesh.visible = layer.n > 0;
		if ( layer.n === 0 ) return;
		if ( Array.isArray( layer.buffer.updateRanges ) ) {

			layer.buffer.updateRanges.length = 0;
			layer.buffer.updateRanges.push( { start: 0, count: layer.n * FLORA_RECORD } );

		}
		layer.buffer.needsUpdate = true;

	}

	_rebuildMacro( vx, vz ) {

		this._macroDirty = false;
		const d = this.data, t = this.tier, L = this.layers;
		const macroKeys = [
			'palmNear0', 'palmNear1', 'palmNear2', 'palmNear3',
			'palmFar0', 'palmFar1', 'palmFar2', 'palmFar3',
			'tfNear0', 'tfNear1', 'tfNear2', 'tfFar0', 'tfFar1', 'tfFar2',
			'blNear0', 'blNear1', 'blNear2', 'blFar0', 'blFar1', 'blFar2',
		];
		for ( const k of macroKeys ) L[ k ].n = 0;

		const n = Math.ceil( ( t.macroRadius + MACRO_CELL ) / MACRO_CELL );
		const near = [];
		for ( let dz = - n; dz <= n; dz ++ ) {

			for ( let dx = - n; dx <= n; dx ++ ) {

				const cx = this._macroCX + dx, cz = this._macroCZ + dz;
				const cell = this.macroCells.get( cx + ',' + cz );
				if ( ! cell || cell.empty ) continue;
				const dist = Math.hypot( ( cx + 0.5 ) * MACRO_CELL - vx, ( cz + 0.5 ) * MACRO_CELL - vz );
				if ( dist > t.macroRadius + MACRO_CELL * 0.75 ) continue;
				near.push( { cell, dist, bx: cx * MACRO_CELL - d.offsetX, bz: cz * MACRO_CELL - d.offsetZ } );

			}

		}
		near.sort( ( a, b ) => a.dist - b.dist );

		for ( const c of near ) {

			const isNear = c.dist < t.nearTree;
			for ( let i = 0; i < 4; i ++ ) {

				if ( ! ( isNear && this._put( L[ 'palmNear' + i ], c.cell[ 'palm' + i ], c.bx, c.bz ) ) ) {

					this._put( L[ 'palmFar' + i ], c.cell[ 'palm' + i ], c.bx, c.bz );

				}

			}
			for ( let i = 0; i < 3; i ++ ) {

				if ( ! ( isNear && this._put( L[ 'tfNear' + i ], c.cell[ 'tf' + i ], c.bx, c.bz ) ) ) {

					this._put( L[ 'tfFar' + i ], c.cell[ 'tf' + i ], c.bx, c.bz );

				}
				if ( ! ( isNear && this._put( L[ 'blNear' + i ], c.cell[ 'bl' + i ], c.bx, c.bz ) ) ) {

					this._put( L[ 'blFar' + i ], c.cell[ 'bl' + i ], c.bx, c.bz );

				}

			}

		}
		for ( const k of macroKeys ) this._uploadLayer( L[ k ] );

	}

	_rebuildMicro( vx, vz ) {

		this._microDirty = false;
		const d = this.data, t = this.tier, L = this.layers;
		const microKeys = [
			'shrubNear0', 'shrubNear1', 'shrubNear2', 'shrubFar0', 'shrubFar1', 'shrubFar2',
			'fernNear0', 'fernNear1', 'fernNear2', 'fernFar0', 'fernFar1', 'fernFar2',
			'sedgeNear0', 'sedgeNear1', 'sedgeFar0', 'sedgeFar1',
			'calamites0', 'calamites1', 'coconut0',
		];
		for ( const k of microKeys ) L[ k ].n = 0;

		const n = Math.ceil( ( t.microRadius + MICRO_CELL ) / MICRO_CELL );
		const near = [];
		for ( let dz = - n; dz <= n; dz ++ ) {

			for ( let dx = - n; dx <= n; dx ++ ) {

