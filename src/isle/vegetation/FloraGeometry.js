import {
	Vector3, Color, IcosahedronGeometry, InstancedBufferGeometry,
	Float32BufferAttribute, InstancedInterleavedBuffer, InterleavedBufferAttribute,
} from '../engine/index.js';
import { mulberry32 } from './FloraTextures.js';

export const FLORA_RECORD = 12; // aPosScale (4), aQuat (4), aColorScale (4)

const clamp01 = ( x ) => Math.min( 1, Math.max( 0, x ) );
const col = ( r, g, b ) => new Color( r, g, b );

// Builder matching island29's `dt` class (part07.js), packing (cardX, cardY, cardSize, sway) into `aFlora` (vec4f)
class FloraBuilder {

	constructor() {

		this.pos = [];
		this.nor = [];
		this.uv = [];
		this.col = [];
		this.flora = []; // x: cardX, y: cardY, z: cardSize, w: sway
		this.idx = [];
		this.n = 0;

	}

	v( px, py, pz, nx, ny, nz, u, w, c, sway, cx = 0, cy = 0, cs = 0 ) {

		this.pos.push( px, py, pz );
		this.nor.push( nx, ny, nz );
		this.uv.push( u, w );
		this.col.push( c.r, c.g, c.b );
		this.flora.push( cx, cy, cs, sway );
		return this.n ++;

	}

	quad( a, b, c, d ) {

		this.idx.push( a, b, c, a, c, d );

	}

	leafCard( px, py, pz, size, rot, nrm, c, sway ) {

		const cr = Math.cos( rot ), sr = Math.sin( rot );
		const corners = [
			[ - 0.5, - 0.5, 0, 0 ],
			[ 0.5, - 0.5, 1, 0 ],
			[ 0.5, 0.5, 1, 1 ],
			[ - 0.5, 0.5, 0, 1 ],
		];
		const v = [];
		for ( const [ u, d, tx, ty ] of corners ) {

			v.push( this.v(
				px, py, pz,
				nrm.x, nrm.y, nrm.z,
				tx, ty, c, sway,
				u * cr - d * sr, u * sr + d * cr, size
			) );

		}
		this.quad( v[ 0 ], v[ 1 ], v[ 2 ], v[ 3 ] );

	}

	tube( pts, radii, sides, colAt, swayAt ) {

		let prev = null;
		for ( let i = 0; i < pts.length; i ++ ) {

			const t = i / ( pts.length - 1 );
			const tang = new Vector3().subVectors( pts[ Math.min( i + 1, pts.length - 1 ) ], pts[ Math.max( i - 1, 0 ) ] ).normalize();
			if ( tang.lengthSq() < 1e-6 ) tang.set( 0, 1, 0 );
			const a = new Vector3( 1, 0, 0 ).cross( tang ).normalize();
			if ( a.lengthSq() < 1e-6 ) a.set( 1, 0, 0 );
			const b = new Vector3().crossVectors( a, tang ).normalize();
			const ring = [];
			const c = colAt( t );
			const sw = swayAt( t );
			for ( let s = 0; s <= sides; s ++ ) {

				const ang = ( s / sides ) * Math.PI * 2;
				const nx = a.x * Math.cos( ang ) + b.x * Math.sin( ang );
				const ny = a.y * Math.cos( ang ) + b.y * Math.sin( ang );
				const nz = a.z * Math.cos( ang ) + b.z * Math.sin( ang );
				ring.push( this.v(
					pts[ i ].x + nx * radii[ i ],
					pts[ i ].y + ny * radii[ i ],
					pts[ i ].z + nz * radii[ i ],
					nx, ny, nz,
					2 + s / sides, t,
					c, sw
				) );

			}
			if ( prev ) {

				for ( let s = 0; s < sides; s ++ ) this.quad( prev[ s ], prev[ s + 1 ], ring[ s + 1 ], ring[ s ] );

			}
			prev = ring;

		}

	}

	frond( origin, yaw, len, width, pitch0, droop, segs, tint, swayAmp, vFold = 0.16, twist = 0 ) {

		const ux = Math.cos( yaw ), uz = Math.sin( yaw );
		const px = - uz, pz = ux;
		const p = origin.clone();
		const step = len / segs;
		const rows = [];
		for ( let i = 0; i <= segs; i ++ ) {

			const w = i / segs;
			const elev = pitch0 - droop * Math.pow( w, 1.7 );
			const ce = Math.cos( elev ), se = Math.sin( elev );
			const hx = ce * ux, hy = se, hz = ce * uz;
			let tx = - pz * hy, ty = pz * hx - px * hz, tz = px * hy;
			const tl = Math.hypot( tx, ty, tz ) || 1;
			tx /= tl; ty /= tl; tz /= tl;

			const tw = twist * w;
			const qx = px * Math.cos( tw ) + tx * Math.sin( tw );
			const qy = ty * Math.sin( tw );
			const qz = pz * Math.cos( tw ) + tz * Math.sin( tw );

			const halfW = width * 0.5;
			const foldLift = vFold * halfW;
			const nx = tx * 0.55, ny = ty * 0.55 + 0.45, nz = tz * 0.55;
			const sw = swayAmp * w * w;
			const c = tint.clone().multiplyScalar( 0.62 + 0.38 * Math.min( 1, w * 1.4 ) );

			const vL = this.v( p.x - qx * halfW + tx * foldLift, p.y - qy * halfW + ty * foldLift, p.z - qz * halfW + tz * foldLift, nx, ny, nz, 0, w, c, sw );
			const vM = this.v( p.x, p.y, p.z, nx, ny, nz, 0.5, w, c, sw );
			const vR = this.v( p.x + qx * halfW + tx * foldLift, p.y + qy * halfW + ty * foldLift, p.z + qz * halfW + tz * foldLift, nx, ny, nz, 1, w, c, sw );
			rows.push( [ vL, vM, vR ] );
			p.x += hx * step;
			p.y += hy * step;
			p.z += hz * step;

		}
		for ( let i = 0; i < segs; i ++ ) {

			const a = rows[ i ], b = rows[ i + 1 ];
			this.quad( a[ 0 ], a[ 1 ], b[ 1 ], b[ 0 ] );
			this.quad( a[ 1 ], a[ 2 ], b[ 2 ], b[ 1 ] );

		}

	}

	blob( cx, cy, cz, rx, ry, detail, warp, colAt, seed ) {

		const ico = new IcosahedronGeometry( 1, detail );
		const pos = ico.getAttribute( 'position' );
		const idx = ico.index;
		const u = seed * 0.37;
		const base = this.n;
		const deform = ( x, y, z ) => 1 + warp * (
			Math.sin( x * 2.9 + u ) * Math.cos( y * 2.3 + u * 1.7 ) +
			0.6 * Math.sin( z * 4.1 + x * 3.3 + u * 0.6 ) * Math.cos( y * 3.7 - z * 2.1 ) +
			0.35 * Math.sin( x * 7.3 + z * 6.1 + u )
		);
		for ( let i = 0; i < pos.count; i ++ ) {

			const x = pos.getX( i ), y = pos.getY( i ), z = pos.getZ( i );
			const g = deform( x, y, z );
			this.v( cx + x * rx * g, cy + y * ry * g, cz + z * rx * g, x, y, z, 2, 0.5, colAt( y, ( y + 1 ) * 0.5 ), 0 );

		}
		if ( idx ) {

			for ( let i = 0; i < idx.count; i += 3 ) {

				this.idx.push( base + idx.getX( i ), base + idx.getX( i + 1 ), base + idx.getX( i + 2 ) );

			}

		} else {

			for ( let i = 0; i < pos.count; i += 3 ) {

				this.idx.push( base + i, base + i + 1, base + i + 2 );

			}

		}

	}

}

function populateLeafCrown( builder, rand, lobes, center, halfH, cardsPerLobe, lodSkip, isLod, cDark, cBright, sizeMul, swayAmp ) {

	const dir = new Vector3();
	const nrm = new Vector3();
	const out = new Vector3();
	const pt = new Vector3();
	for ( const lobe of lobes ) {

		for ( let i = 0; i < cardsPerLobe; i ++ ) {

			const y = rand() * 2 - 1;
			const az = rand() * Math.PI * 2;
			const rXZ = Math.sqrt( 1 - y * y );
			dir.set( rXZ * Math.cos( az ), y * 0.85, rXZ * Math.sin( az ) ).normalize();
			const dist = lobe.r * ( 0.5 + 0.5 * Math.sqrt( rand() ) );
			pt.copy( lobe.c ).addScaledVector( dir, dist );
			out.subVectors( pt, center ).normalize();
			nrm.copy( dir ).multiplyScalar( 0.55 ).addScaledVector( out, 0.45 );
			nrm.y += 0.22;
			nrm.normalize();

			const cardSize = lobe.r * sizeMul * ( 0.85 + 0.35 * rand() );
			const cardRot = rand() * Math.PI * 2;
			const hNorm = clamp01( ( pt.y - ( center.y - halfH ) ) / ( 2 * halfH ) );
			const shade = clamp01( 0.18 + 0.5 * hNorm + 0.32 * ( dist / lobe.r ) + ( rand() - 0.5 ) * 0.22 );
			const c = cDark.clone().lerp( cBright, shade ).multiplyScalar( 0.6 + 0.4 * shade );

			if ( ! isLod || i % lodSkip === 0 ) {

				builder.leafCard(
					pt.x, pt.y, pt.z,
					isLod ? cardSize * Math.sqrt( lodSkip ) * 0.92 : cardSize,
					cardRot, nrm, c,
					swayAmp * ( 0.6 + 0.4 * hNorm )
				);

			}

		}

	}

}

export function createInstancedFlora( builder, capacity ) {

	const geometry = new InstancedBufferGeometry();
	geometry.setAttribute( 'position', new Float32BufferAttribute( builder.pos, 3 ) );
	geometry.setAttribute( 'normal', new Float32BufferAttribute( builder.nor, 3 ) );
	geometry.setAttribute( 'uv', new Float32BufferAttribute( builder.uv, 2 ) );
	geometry.setAttribute( 'color', new Float32BufferAttribute( builder.col, 3 ) );
	geometry.setAttribute( 'aFlora', new Float32BufferAttribute( builder.flora, 4 ) );
	geometry.setIndex( builder.idx );

	const data = new Float32Array( capacity * FLORA_RECORD );
	const buffer = new InstancedInterleavedBuffer( data, FLORA_RECORD );
	geometry.setAttribute( 'aPosScale', new InterleavedBufferAttribute( buffer, 4, 0 ) );
	geometry.setAttribute( 'aQuat', new InterleavedBufferAttribute( buffer, 4, 4 ) );
	geometry.setAttribute( 'aColorScale', new InterleavedBufferAttribute( buffer, 4, 8 ) );
	geometry.instanceCount = 0;

	return { geometry, data, buffer, capacity };

}

// ---------------------------------------------------------------------------
// island29 Species Builders
// ---------------------------------------------------------------------------

// Palm trunk natural lean info (island29's Ps)
export function palmLeanOf( seed ) {

	const rand = mulberry32( seed );
	const h = 8 + rand() * 9;
	return { a: rand() * Math.PI * 2, bend: ( 0.12 + rand() * 0.24 ) * h };

}

// 1. Coconut Palm Tree (island29's Gs)
export function buildPalm( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const height = 8 + rand() * 9;
	const leanAng = rand() * Math.PI * 2;
	const bend = ( 0.12 + rand() * 0.24 ) * height;
	const pts = [], radii = [];
	const segs = isLod ? 4 : 10;
	for ( let i = 0; i <= segs; i ++ ) {

		const t = i / segs;
		pts.push( new Vector3(
			Math.cos( leanAng ) * bend * t * t,
			- 0.4 + ( height + 0.4 ) * t,
			Math.sin( leanAng ) * bend * t * t
		) );
		radii.push(
			0.27 * ( 1 - 0.38 * t ) * ( 1 + 0.07 * Math.sin( t * 46 ) ) * ( 1 + 0.75 * Math.pow( 1 - t, 9 ) )
		);

	}
	b.tube(
		pts, radii, isLod ? 5 : 8,
		( t ) => col( 0.34, 0.28, 0.20 ).lerp( col( 0.24, 0.20, 0.14 ), t * 0.8 ),
		( t ) => t * t * 0.028
	);

	const crown = pts[ segs ];
	const fronds = 15;
	for ( let i = 0; i < fronds; i ++ ) {

		const yaw = ( i / fronds ) * Math.PI * 2 * 2.618 + rand() * 0.25;
		const tier = Math.pow( rand(), 0.75 );
		const pitch = 0.98 - 0.9 * tier + ( rand() - 0.5 ) * 0.1;
		const droop = 0.6 + 1.35 * tier;
		const len = height * ( 0.36 + rand() * 0.12 ) * ( 0.78 + 0.3 * tier );
		const tint = col( 0.82, 0.95, 0.60 ).lerp( col( 1.0, 1.05, 0.70 ), rand() );
		const twist = ( rand() - 0.5 ) * 0.6;
		b.frond( new Vector3( crown.x, crown.y - 0.15, crown.z ), yaw, len, len * 0.95, pitch, droop, isLod ? 3 : 7, tint, 0.07, 0.2, twist );

	}
	if ( ! isLod ) {

		// Dried golden-brown skirt fronds beneath crown
		for ( let i = 0; i < 4; i ++ ) {

			const yaw = rand() * Math.PI * 2;
			b.frond( new Vector3( crown.x, crown.y - 0.5, crown.z ), yaw, height * 0.22, height * 0.2, - 0.2, 0.9, 4, col( 0.55, 0.50, 0.28 ), 0.05, 0.1 );

		}
		// Clustered coconuts under the fronds
		for ( let i = 0; i < 5; i ++ ) {

			const yaw = rand() * Math.PI * 2;
			b.blob( crown.x + Math.cos( yaw ) * 0.42, crown.y - 0.55, crown.z + Math.sin( yaw ) * 0.42, 0.2, 0.24, 1, 0.1, () => col( 0.38, 0.30, 0.12 ), seed + i );

		}

	}
	return b;

}

// 2. Tropical Tree Fern (island29's dr)
export function buildTreeFern( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const branched = ( seed & 1 ) === 0;
	const height = branched ? 13.5 + rand() * 6.5 : 8.8 + rand() * 5.2;
	const leanAng = rand() * Math.PI * 2;
	const bend = ( rand() - 0.5 ) * 0.06 * height;
	const bx = Math.cos( leanAng ) * bend, bz = Math.sin( leanAng ) * bend;
	const r0 = branched ? height * 0.026 : height * 0.034;
	const segs = isLod ? 4 : 9;
	const pts = [], radii = [];
	for ( let i = 0; i <= segs; i ++ ) {

		const t = i / segs;
		pts.push( new Vector3( bx * t * t, - 0.55 + ( height + 0.55 ) * t, bz * t * t ) );
		const buttress = 1 + ( branched ? 1.45 : 1.75 ) * Math.pow( 1 - t, 5 );
		radii.push( r0 * ( 1 - 0.48 * t ) * buttress );

	}
	const trunkCol = ( t ) => col( 0.22, 0.25, 0.16 ).lerp( col( 0.32, 0.35, 0.22 ), t );
	b.tube( pts, radii, isLod ? 5 : 8, trunkCol, ( t ) => t * t * 0.014 );

	// Fibrous aerial root buttresses
	const roots = 16;
	const rootH = height * ( branched ? 0.22 : 0.28 );
	for ( let i = 0; i < roots; i ++ ) {

		const ang = ( i / roots ) * Math.PI * 2 + ( rand() - 0.5 ) * 0.28;
		const spread = r0 * ( 2.5 + rand() * 2.0 );
		const hTop = rootH * ( 0.65 + rand() * 0.45 );
		const midR = spread * ( 0.58 + rand() * 0.18 );
		if ( ! isLod || i % 4 === 0 ) {

			b.tube(
				[
					new Vector3( Math.cos( ang ) * r0 * 0.85, hTop, Math.sin( ang ) * r0 * 0.85 ),
					new Vector3( Math.cos( ang + 0.08 ) * midR, hTop * 0.45, Math.sin( ang + 0.08 ) * midR ),
					new Vector3( Math.cos( ang ) * spread, - 0.55, Math.sin( ang ) * spread ),
				],
				[ 0.045, 0.055, 0.03 ],
				isLod ? 3 : 4,
				( t ) => col( 0.14, 0.13, 0.10 ).lerp( col( 0.08, 0.08, 0.06 ), t ),
				() => 0
			);

		}

	}

	const top = pts[ segs ];
	if ( branched ) {

		const span = height * ( 0.25 + rand() * 0.05 );
		const lift = span * 0.48;
		for ( let i = 0; i < 6; i ++ ) {

			const ang = ( i / 6 ) * Math.PI * 2 + rand() * 0.45;
			const r = span * ( 0.62 + rand() * 0.25 );
			const tx = top.x + Math.cos( ang ) * r;
			const tz = top.z + Math.sin( ang ) * r;
			const ty = top.y + lift * ( 0.35 + rand() * 0.25 );
			if ( ! isLod ) {

				b.tube(
					[
						new Vector3( top.x, top.y - 0.4, top.z ),
						new Vector3( top.x + Math.cos( ang ) * r * 0.5, top.y + lift * 0.25, top.z + Math.sin( ang ) * r * 0.5 ),
						new Vector3( tx, ty, tz ),
					],
					[ r0 * 0.48, r0 * 0.3, r0 * 0.14 ],
					5, trunkCol, ( t ) => 0.01 + t * 0.015
				);

			}
			for ( let k = 0; k < 3; k ++ ) {

				const fYaw = ang + ( k - 1 ) * 0.48 + ( rand() - 0.5 ) * 0.2;
				const fLen = height * ( 0.18 + rand() * 0.07 );
				const tint = col( 0.68, 0.86, 0.42 ).lerp( col( 0.92, 1.02, 0.58 ), rand() );
				b.frond( new Vector3( tx * 0.65 + top.x * 0.35, ty - 0.15, tz * 0.65 + top.z * 0.35 ), fYaw, fLen, fLen * 0.46, 0.45 + rand() * 0.35, 1.05 + rand() * 0.45, isLod ? 3 : 6, tint, 0.05, 0.16 );

			}

		}
		for ( let i = 0; i < 8; i ++ ) {

			const fYaw = ( i / 8 ) * Math.PI * 2 + rand() * 0.3;
			const fLen = height * ( 0.21 + rand() * 0.06 );
			const tint = col( 0.58, 0.78, 0.36 ).lerp( col( 0.84, 0.96, 0.52 ), rand() );
			b.frond( new Vector3( top.x, top.y - 0.3, top.z ), fYaw, fLen, fLen * 0.42, 0.75 + rand() * 0.25, 1.35 + rand() * 0.35, isLod ? 3 : 6, tint, 0.055, 0.15 );

		}

	} else {

		for ( let i = 0; i < 20; i ++ ) {

			const t = i / 20;
			const fYaw = t * Math.PI * 2 * 2.39996 + ( rand() - 0.5 ) * 0.18;
			const ring = t < 0.35 ? 0 : t < 0.75 ? 1 : 2;
			const pitch = ring === 0 ? 1.05 + rand() * 0.2 : ring === 1 ? 0.55 + rand() * 0.25 : - 0.05 + rand() * 0.25;
			const droop = ring === 0 ? 0.75 + rand() * 0.3 : ring === 1 ? 1.15 + rand() * 0.35 : 1.35 + rand() * 0.35;
			const fLen = height * ( ring === 1 ? 0.38 : 0.31 ) * ( 0.88 + rand() * 0.24 );
			const tint = col( 0.68, 0.88, 0.42 ).lerp( col( 0.96, 1.08, 0.62 ), 1 - ring * 0.28 + ( rand() - 0.5 ) * 0.2 );
			const twist = ( rand() - 0.5 ) * 0.35;
			b.frond( new Vector3( top.x, top.y - ring * 0.18, top.z ), fYaw, fLen, fLen * 0.48, pitch, droop, isLod ? 3 : 7, tint, 0.065, 0.18, twist );

		}

	}
	return b;

}

// 3. Tropical Broadleaf Canopy Tree (island29's Vs)
export function buildBroadleaf( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const height = 12 + rand() * 9.5;
	const bend = ( rand() - 0.5 ) * 0.12 * height;
	const ang = rand() * Math.PI * 2;
	const bx = Math.cos( ang ) * bend, bz = Math.sin( ang ) * bend;
	const r0 = height * 0.03;
	const trunkTop = height * 0.74;
	const spine = ( t ) => new Vector3( bx * t * t + Math.sin( t * 5 + seed ) * 0.006 * height, - 0.6 + ( trunkTop + 0.6 ) * t, bz * t * t );
	const segs = isLod ? 3 : 7;
	const pts = [], radii = [];
	for ( let i = 0; i <= segs; i ++ ) {

		const t = i / segs;
		pts.push( spine( t ) );
		radii.push( r0 * ( 1 - 0.58 * t ) * ( 1 + 1.25 * Math.pow( 1 - t, 6 ) ) );

	}
	const barkA = () => col( 0.20, 0.15, 0.10 );
	const barkB = () => col( 0.12, 0.10, 0.075 );
	b.tube( pts, radii, isLod ? 5 : 8, ( t ) => barkA().lerp( barkB(), t ), ( t ) => t * t * 0.012 );

	const apex = spine( 1 );
	const crownR = height * ( 0.27 + rand() * 0.06 );
	const crownH = crownR * ( 0.78 + rand() * 0.18 );
	const baseC = apex.y - crownH * 0.05;
	const center = new Vector3( apex.x, baseC, apex.z );
	const lobes = [ { c: new Vector3( apex.x, baseC + crownH * 0.5, apex.z ), r: crownR * 0.6 } ];
	for ( let i = 0; i < 6; i ++ ) {

		const a = ( i / 6 ) * Math.PI * 2 + rand() * 0.8;
		const dist = crownR * ( 0.52 + 0.26 * rand() );
		const lc = new Vector3( apex.x + Math.cos( a ) * dist, baseC + ( rand() - 0.4 ) * crownH * 0.85, apex.z + Math.sin( a ) * dist );
		const lr = crownR * ( 0.46 + 0.18 * rand() );
		lobes.push( { c: lc, r: lr } );
		const fork = spine( 0.58 + 0.32 * rand() );
		if ( ! isLod ) {

			const tip = new Vector3().lerpVectors( fork, lc, 0.88 );
			const mid = new Vector3().lerpVectors( fork, tip, 0.5 );
			mid.y += dist * 0.16;
			b.tube( [ fork, mid, tip ], [ r0 * 0.4, r0 * 0.27, r0 * 0.12 ], 5, ( t ) => barkA().lerp( barkB(), 0.3 + t * 0.4 ), ( t ) => 0.004 + t * 0.008 );

		}

	}
	populateLeafCrown( b, rand, lobes, center, crownH, 16, 4, isLod, col( 0.20, 0.36, 0.10 ), col( 0.56, 0.76, 0.25 ), 1.0, 0.03 );
	return b;

}

// 4. Tropical Shrub / Bush (island29's _s)
export function buildShrub( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const height = 1.15 + rand() * 1.45;
	const spread = height * ( 0.55 + rand() * 0.25 );
	const center = new Vector3( 0, height * 0.45, 0 );
	const lobes = [ { c: new Vector3( 0, height * 0.62, 0 ), r: height * 0.42 } ];
	for ( let i = 0; i < 4; i ++ ) {

		const ang = ( i / 4 ) * Math.PI * 2 + rand() * 0.9;
		const d = spread * ( 0.45 + 0.3 * rand() );
		const r = height * ( 0.3 + 0.12 * rand() );
		lobes.push( { c: new Vector3( Math.cos( ang ) * d, r * 0.95, Math.sin( ang ) * d ), r } );
		if ( ! isLod ) {

			b.tube(
				[
					new Vector3( 0, - 0.15, 0 ),
					new Vector3( Math.cos( ang ) * d * 0.5, r * 0.6, Math.sin( ang ) * d * 0.5 ),
					new Vector3( Math.cos( ang ) * d * 0.85, r * 0.9, Math.sin( ang ) * d * 0.85 ),
				],
				[ 0.045, 0.03, 0.015 ], 4,
				() => col( 0.14, 0.11, 0.08 ),
				() => 0.004
			);

		}

	}
	populateLeafCrown( b, rand, lobes, center, height * 0.5, 9, 3, isLod, col( 0.17, 0.32, 0.09 ), col( 0.52, 0.74, 0.24 ), 1.05, 0.032 );
	return b;

}

// 5. Tropical Fern Rosette (island29's Us)
export function buildFern( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const size = 0.95 + rand() * 0.7;
	const count = isLod ? 7 : 11;
	for ( let i = 0; i < count; i ++ ) {

		const yaw = ( i / count ) * Math.PI * 2 + ( rand() - 0.5 ) * 0.45;
		const len = size * ( 0.85 + rand() * 0.45 );
		const pitch = 0.82 + rand() * 0.38;
		const droop = 1.0 + rand() * 0.45;
		const tint = col( 0.78, 1.0, 0.52 ).lerp( col( 1.0, 1.1, 0.68 ), rand() );
		const twist = ( rand() - 0.5 ) * 0.35;
		b.frond( new Vector3( Math.cos( yaw ) * 0.04, 0, Math.sin( yaw ) * 0.04 ), yaw, len, len * 0.42, pitch, droop, isLod ? 2 : 5, tint, 0.06, 0.1, twist );

	}
	return b;

}

// 6. Calamites / Tropical Horsetail Stand (island29's sn)
export function buildCalamites( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const stems = isLod ? 5 : 10;
	for ( let s = 0; s < stems; s ++ ) {

		const ang = ( s / stems ) * Math.PI * 2 + rand() * 0.5;
		const rad = Math.sqrt( rand() ) * 0.7;
		const ox = Math.cos( ang ) * rad, oz = Math.sin( ang ) * rad;
		const h = 1.85 + rand() * 2.3;
		const lean = ( 0.04 + rand() * 0.14 ) * h;
		const la = rand() * Math.PI * 2;
		const lx = Math.cos( la ) * lean, lz = Math.sin( la ) * lean;
		const r0 = 0.04 + rand() * 0.026;
		const segs = 5;
		const pts = [], radii = [];
		for ( let i = 0; i <= segs; i ++ ) {

			const t = i / segs;
			pts.push( new Vector3( ox + lx * t * t, - 0.15 + ( h + 0.15 ) * t, oz + lz * t * t ) );
			radii.push( r0 * ( 1 - 0.58 * t ) );

		}
		b.tube( pts, radii, isLod ? 4 : 6, ( t ) => col( 0.16, 0.28, 0.08 ).lerp( col( 0.30, 0.44, 0.14 ), t ), ( t ) => 0.035 * t * t );
		for ( let i = 1; i <= segs; i ++ ) {

			const t = i / ( segs + 0.35 );
			const wx = ox + lx * t * t, wy = - 0.15 + ( h + 0.15 ) * t, wz = oz + lz * t * t;
			const whorl = isLod ? 4 : 7;
			const wLen = ( 0.34 + 0.22 * ( 1 - Math.abs( t - 0.55 ) * 1.5 ) ) * ( h / 2.8 );
			for ( let k = 0; k < whorl; k ++ ) {

				const yaw = ( k / whorl ) * Math.PI * 2 + i * 0.4 + rand() * 0.2;
				const tint = col( 0.18, 0.35, 0.08 ).lerp( col( 0.38, 0.54, 0.16 ), t );
				// Solid strap needle (uv.x = 2 bypasses alpha test)
				const p0 = new Vector3( wx, wy, wz );
				b.tube(
					[ p0, new Vector3( wx + Math.cos( yaw ) * wLen * 0.6, wy + wLen * 0.36, wz + Math.sin( yaw ) * wLen * 0.6 ), new Vector3( wx + Math.cos( yaw ) * wLen, wy + wLen * 0.48, wz + Math.sin( yaw ) * wLen ) ],
					[ 0.016, 0.011, 0.003 ],
					3,
					() => tint,
					() => 0.05 * t
				);

			}

		}

	}
	return b;

}

// 7. Sedge / Fountain Tussock Grass Plant (island29's cn, solid curved blades — zero alpha discard)
export function buildSedge( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const blades = isLod ? 9 : 20;
	for ( let i = 0; i < blades; i ++ ) {

		const yaw = ( i / blades ) * Math.PI * 2 + ( rand() - 0.5 ) * 0.45;
		const r = Math.sqrt( rand() ) * 0.28;
		const ox = Math.cos( yaw ) * r, oz = Math.sin( yaw ) * r;
		const len = 0.65 + rand() * 0.85;
		const width = ( 0.032 + rand() * 0.022 ) * ( isLod ? 1.45 : 1.0 );
		const pitch0 = 1.08 + rand() * 0.22;
		const droop = 1.15 + rand() * 0.5;
		const segs = isLod ? 2 : 4;
		const cBase = col( 0.11, 0.20, 0.05 );
		const cTip = col( 0.26, 0.38, 0.11 ).lerp( col( 0.48, 0.43, 0.19 ), rand() * 0.55 );

		const ux = Math.cos( yaw ), uz = Math.sin( yaw );
		const px = - uz, pz = ux;
		let x = ox, y = - 0.04, z = oz;
		const step = len / segs;
		const rows = [];
		for ( let s = 0; s <= segs; s ++ ) {

			const t = s / segs;
			const elev = pitch0 - droop * Math.pow( t, 1.65 );
			const ce = Math.cos( elev ), se = Math.sin( elev );
			const halfW = width * ( 1 - t * 0.88 );
			const c = cBase.clone().lerp( cTip, t );
			const sw = 0.08 * t * t;
			const v0 = b.v( x - px * halfW, y, z - pz * halfW, - pz * 0.3, 0.85, px * 0.3, 2.0, t, c, sw );
			const v1 = b.v( x + px * halfW, y, z + pz * halfW, pz * 0.3, 0.85, - px * 0.3, 2.5, t, c, sw );
			rows.push( [ v0, v1 ] );
			x += ce * ux * step;
			y += se * step;
			z += ce * uz * step;

		}
		for ( let s = 0; s < segs; s ++ ) {

			b.quad( rows[ s ][ 0 ], rows[ s ][ 1 ], rows[ s + 1 ][ 1 ], rows[ s + 1 ][ 0 ] );

		}

	}
	return b;

}

// 8. Fallen Coconut (island29's hr)
export function buildCoconut( seed ) {

	const b = new FloraBuilder();
	b.blob( 0, 0.11, 0, 0.13, 0.16, 1, 0.08, () => col( 0.9, 0.9, 0.9 ), seed );
	return b;

}
