import { Texture } from '../engine/gpu/Texture.js';
import { generateMipmaps } from '../engine/gpu/Mipmaps.js';

// Seeded PRNG matching island29's Ie() (mulberry32)
export function mulberry32( seed ) {

	let e = seed >>> 0;
	return function () {

		e = ( e + 1831565813 ) >>> 0;
		let t = e;
		t = Math.imul( t ^ ( t >>> 15 ), t | 1 );
		t ^= t + Math.imul( t ^ ( t >>> 7 ), t | 61 );
		return ( ( t ^ ( t >>> 14 ) ) >>> 0 ) / 4294967296;

	};

}

// Convert sRGB byte (0..255) to linear byte (0..255) with alpha pre-preserved for clean mipmaps
const SRGB_TO_LIN = new Uint8Array( 256 );
for ( let i = 0; i < 256; i ++ ) {

	const s = i / 255;
	const lin = s <= 0.04045 ? s / 12.92 : Math.pow( ( s + 0.055 ) / 1.055, 2.4 );
	SRGB_TO_LIN[ i ] = Math.min( 255, Math.max( 0, Math.round( lin * 255 ) ) );

}

function makeCanvasTexture( label, drawFn, size = 512 ) {

	const canvas = document.createElement( 'canvas' );
	canvas.width = canvas.height = size;
	const ctx = canvas.getContext( '2d' );
	drawFn( ctx, size );
	const img = ctx.getImageData( 0, 0, size, size ).data;
	const out = new Uint8Array( size * size * 4 );

	// Bleed RGB into transparent neighbours slightly so mipmaps never get dark halos around alpha-tested fronds
	for ( let i = 0; i < img.length; i += 4 ) {

		out[ i ] = SRGB_TO_LIN[ img[ i ] ];
		out[ i + 1 ] = SRGB_TO_LIN[ img[ i + 1 ] ];
		out[ i + 2 ] = SRGB_TO_LIN[ img[ i + 2 ] ];
		out[ i + 3 ] = img[ i + 3 ];

	}
	for ( let pass = 0; pass < 2; pass ++ ) {

		for ( let y = 0; y < size; y ++ ) {

			for ( let x = 0; x < size; x ++ ) {

				const o = ( y * size + x ) * 4;
				if ( out[ o + 3 ] > 16 ) continue;
				let r = 0, g = 0, b = 0, n = 0;
				for ( let dy = - 1; dy <= 1; dy ++ ) {

					const yy = y + dy;
					if ( yy < 0 || yy >= size ) continue;
					for ( let dx = - 1; dx <= 1; dx ++ ) {

						const xx = x + dx;
						if ( xx < 0 || xx >= size ) continue;
						const no = ( yy * size + xx ) * 4;
						if ( out[ no + 3 ] > 32 ) {

							r += out[ no ];
							g += out[ no + 1 ];
							b += out[ no + 2 ];
							n ++;

						}

					}

				}
				if ( n > 0 ) {

					out[ o ] = ( r / n ) | 0;
					out[ o + 1 ] = ( g / n ) | 0;
					out[ o + 2 ] = ( b / n ) | 0;

				}

			}

		}

	}

	const tex = new Texture( {
		label,
		width: size,
		height: size,
		format: 'rgba8unorm',
		mips: true,
		usage: [ 'sample', 'copyDst', 'render' ],
		data: out,
	} );
	generateMipmaps( tex );
	return tex;

}

function drawPinna( ctx, x0, y0, len, halfW, angle, curve, colBase, colTip ) {

	const x1 = x0 + Math.cos( angle ) * len;
	const y1 = y0 + Math.sin( angle ) * len;
	const cx = x0 + Math.cos( angle + curve ) * len * 0.55;
	const cy = y0 + Math.sin( angle + curve ) * len * 0.55;
	const nx = - Math.sin( angle ) * halfW;
	const ny = Math.cos( angle ) * halfW;
	const grad = ctx.createLinearGradient( x0, y0, x1, y1 );
	grad.addColorStop( 0, colBase );
	grad.addColorStop( 1, colTip );
	ctx.fillStyle = grad;
	ctx.beginPath();
	ctx.moveTo( x0 + nx * 0.5, y0 + ny * 0.5 );
	ctx.quadraticCurveTo( cx + nx, cy + ny, x1, y1 );
	ctx.quadraticCurveTo( cx - nx, cy - ny, x0 - nx * 0.5, y0 - ny * 0.5 );
	ctx.fill();

}

// island29's mn(): pinnate coconut palm frond texture
export function createPalmFrondTexture() {

	return makeCanvasTexture( 'floraPalmFrond', ( ctx, S ) => {

		const rand = mulberry32( 7 );
		ctx.clearRect( 0, 0, S, S );
		const pairs = 46;
		for ( let s = 0; s < pairs; s ++ ) {

			const c = s / ( pairs - 1 );
			const y = S * ( 0.985 - c * 0.95 );
			const env = Math.pow( Math.sin( Math.PI * Math.min( 1, 0.1 + 0.9 * Math.pow( c, 0.85 ) ) ), 0.9 );
			const len = S * 0.485 * Math.max( 0.1, env ) * ( 0.9 + rand() * 0.2 );
			const sweep = 0.62 + 0.45 * c + ( rand() - 0.5 ) * 0.1;
			for ( const side of [ - 1, 1 ] ) {

				const l = 0.8 + rand() * 0.35;
				const ang = side < 0 ? Math.PI + sweep : - sweep;
				const c0 = `rgb(${ ( 46 * l ) | 0 },${ ( 104 * l ) | 0 },${ ( 30 * l ) | 0 })`;
				const c1 = `rgb(${ ( 112 * l ) | 0 },${ ( 172 * l ) | 0 },${ ( 54 * l ) | 0 })`;
				drawPinna( ctx, S * 0.5, y, len, S * 0.0068, ang, side * 0.12, c0, c1 );

			}

		}
		ctx.strokeStyle = '#35561f';
		ctx.lineWidth = S * 0.012;
		ctx.lineCap = 'round';
		ctx.beginPath();
		ctx.moveTo( S * 0.5, S );
		ctx.quadraticCurveTo( S * 0.5, S * 0.45, S * 0.5, S * 0.02 );
		ctx.stroke();

		ctx.strokeStyle = 'rgba(160,190,90,0.6)';
		ctx.lineWidth = S * 0.004;
		ctx.beginPath();
		ctx.moveTo( S * 0.5 - 1, S );
		ctx.quadraticCurveTo( S * 0.5, S * 0.45, S * 0.5, S * 0.02 );
		ctx.stroke();

	}, 512 );

}

// island29's fn(): bipinnate fern frond texture
export function createFernFrondTexture() {

	return makeCanvasTexture( 'floraFernFrond', ( ctx, S ) => {

		const rand = mulberry32( 31 );
		ctx.clearRect( 0, 0, S, S );
		const pairs = 52;
		for ( let s = 0; s < pairs; s ++ ) {

			const c = s / ( pairs - 1 );
			const y = S * ( 0.99 - c * 0.96 );
			const env = Math.pow( Math.sin( Math.PI * Math.min( 1, 0.06 + 0.94 * Math.pow( c, 0.8 ) ) ), 0.72 );
			const len = S * 0.48 * Math.max( 0.06, env );
			const sweep = 0.78 + 0.42 * c;
			for ( const side of [ - 1, 1 ] ) {

				const l = 0.82 + rand() * 0.32;
				const ang = side < 0 ? Math.PI + sweep : - sweep;
				const x0 = S * 0.5;
				const sub = 8;
				const dx = Math.cos( ang ), dy = Math.sin( ang );
				for ( let v = 0; v < sub; v ++ ) {

					const b = ( v + 0.45 ) / sub;
					const px = x0 + dx * len * b;
					const py = y + dy * len * b;
					const w = len * 0.19 * ( 1 - b * 0.72 );
					for ( const E of [ - 1, 1 ] ) {

						drawPinna(
							ctx, px, py, w, S * 0.0065, ang + E * 0.98, 0.12 * E,
							`rgb(${ ( 44 * l ) | 0 },${ ( 116 * l ) | 0 },${ ( 28 * l ) | 0 })`,
							`rgb(${ ( 132 * l ) | 0 },${ ( 202 * l ) | 0 },${ ( 62 * l ) | 0 })`
						);

					}

				}
				ctx.strokeStyle = 'rgba(42,92,28,0.92)';
				ctx.lineWidth = S * 0.0046;
				ctx.beginPath();
				ctx.moveTo( x0, y );
				ctx.lineTo( x0 + dx * len, y + dy * len );
				ctx.stroke();

			}

		}
		ctx.strokeStyle = '#386824';
		ctx.lineWidth = S * 0.012;
		ctx.lineCap = 'round';
		ctx.beginPath();
		ctx.moveTo( S * 0.5, S );
		ctx.lineTo( S * 0.5, S * 0.02 );
		ctx.stroke();

	}, 512 );

}

// island29's hn(): botanical leaf-cluster texture for shrubs & tropical trees
export function createLeafClusterTexture() {

	return makeCanvasTexture( 'floraLeafCluster', ( ctx, S ) => {

		const rand = mulberry32( 99 );
		ctx.clearRect( 0, 0, S, S );
		const cx = S / 2, cy = S / 2;
		const rgb = ( r, g, b ) => `rgb(${ Math.min( 255, r ) | 0 },${ Math.min( 255, g ) | 0 },${ Math.min( 255, b ) | 0 })`;
		ctx.lineCap = 'round';
		for ( let n = 0; n < 11; n ++ ) {

			const ang = rand() * Math.PI * 2;
			const len = S * ( 0.2 + rand() * 0.17 );
			const bend = ( rand() - 0.5 ) * 0.6;
			ctx.strokeStyle = 'rgba(74,56,34,0.9)';
			ctx.lineWidth = S * ( 0.006 + rand() * 0.004 );
			ctx.beginPath();
			ctx.moveTo( cx, cy );
			ctx.quadraticCurveTo(
				cx + Math.cos( ang + bend ) * len * 0.55,
				cy + Math.sin( ang + bend ) * len * 0.55,
				cx + Math.cos( ang ) * len,
				cy + Math.sin( ang ) * len
			);
			ctx.stroke();

		}
		const leaves = 240;
		for ( let n = 0; n < leaves; n ++ ) {

			const t = n / leaves;
			const ang = rand() * Math.PI * 2;
			const lobe = 0.8 + 0.2 * Math.sin( ang * 3 + 1.3 ) * Math.cos( ang * 2 - 0.4 );
			const l = S * ( 0.044 + rand() * 0.04 );
			const u = l * ( 0.38 + rand() * 0.14 );
			const d = Math.min( Math.pow( rand(), 0.6 ) * S * 0.44 * lobe * ( 0.5 + 0.5 * t ), S * 0.47 - l );
			const px = cx + Math.cos( ang ) * d;
			const py = cy + Math.sin( ang ) * d;
			const f = 0.58 + 0.42 * t + ( rand() - 0.5 ) * 0.18;
			const g = ( 128 + rand() * 62 ) * f;
			const r = g * ( 0.46 + rand() * 0.16 );
			const b = g * ( 0.17 + rand() * 0.12 );
			ctx.save();
			ctx.translate( px, py );
			ctx.rotate( ang + ( rand() - 0.5 ) * 1.5 );
			const grad = ctx.createLinearGradient( 0, - u, 0, u );
			grad.addColorStop( 0, rgb( r * 1.32, g * 1.26, b * 1.15 ) );
			grad.addColorStop( 1, rgb( r * 0.62, g * 0.72, b * 0.66 ) );
			ctx.fillStyle = grad;
			ctx.beginPath();
			ctx.moveTo( 0, 0 );
			ctx.bezierCurveTo( l * 0.28, - u * 1.12, l * 0.74, - u * 0.92, l, 0 );
			ctx.bezierCurveTo( l * 0.74, u * 0.92, l * 0.28, u * 1.12, 0, 0 );
			ctx.fill();
			ctx.strokeStyle = 'rgba(196,226,140,0.32)';
			ctx.lineWidth = Math.max( 1, S * 0.0022 );
			ctx.beginPath();
			ctx.moveTo( l * 0.06, 0 );
			ctx.lineTo( l * 0.9, 0 );
			ctx.stroke();
			ctx.restore();

		}

	}, 512 );

}

// ---------------------------------------------------------------------------
// island29's lean.js — trees on a bank grow out toward the open sky over water
// ---------------------------------------------------------------------------
const _bankFields = new WeakMap();

function bankField( world ) {

	let d = _bankFields.get( world );
	if ( d ) return d;
	const { N, cell, wet, h, inl } = world;
	d = new Float32Array( N * N ).fill( 1e9 );
	for ( let k = 0; k < N * N; k ++ ) {

		if ( wet[ k ] === 1 && h[ k ] < - 0.12 && inl[ k ] > 0.5 ) d[ k ] = 0;

	}
	const a = cell;
	const b = cell * Math.SQRT2;
	for ( let z = 1; z < N - 1; z ++ ) {

		for ( let x = 1; x < N - 1; x ++ ) {

			const k = z * N + x;
			d[ k ] = Math.min( d[ k ], d[ k - 1 ] + a, d[ k - N ] + a, d[ k - N - 1 ] + b, d[ k - N + 1 ] + b );

		}

	}
	for ( let z = N - 2; z > 0; z -- ) {

		for ( let x = N - 2; x > 0; x -- ) {

			const k = z * N + x;
			d[ k ] = Math.min( d[ k ], d[ k + 1 ] + a, d[ k + N ] + a, d[ k + N + 1 ] + b, d[ k + N - 1 ] + b );

		}

	}
	_bankFields.set( world, d );
	return d;

}

function sampleBankDist( world, d, x, z ) {

	const N = world.N;
	const fx = ( x + world.half ) / world.cell - 0.5;
	const fz = ( z + world.half ) / world.cell - 0.5;
	const x0 = Math.max( 0, Math.min( N - 2, Math.floor( fx ) ) );
	const z0 = Math.max( 0, Math.min( N - 2, Math.floor( fz ) ) );
	const u = Math.max( 0, Math.min( 1, fx - x0 ) );
	const v = Math.max( 0, Math.min( 1, fz - z0 ) );
	const k = z0 * N + x0;
	const p = Math.min( d[ k ], 400 ) + ( Math.min( d[ k + 1 ], 400 ) - Math.min( d[ k ], 400 ) ) * u;
	const q = Math.min( d[ k + N ], 400 ) + ( Math.min( d[ k + N + 1 ], 400 ) - Math.min( d[ k + N ], 400 ) ) * u;
	return p + ( q - p ) * v;

}

const LEAN_GAIN = { palm: 1.15, treefern: 0.9, broadleaf: 0.95, calamites: 0.75 };
const LEAN_REACH = 18;

export function leanTree( world, kind, x, z, quat ) {

	const gain = LEAN_GAIN[ kind ];
	if ( ! gain || ! world || ! world.wet || ! world.inl ) return;
	const d = bankField( world );
	const here = sampleBankDist( world, d, x, z );
	if ( here > LEAN_REACH ) return;
	const e = world.cell * 0.6;
	let gx = sampleBankDist( world, d, x + e, z ) - sampleBankDist( world, d, x - e, z );
	let gz = sampleBankDist( world, d, x, z + e ) - sampleBankDist( world, d, x, z - e );
	const g = Math.hypot( gx, gz );
	if ( g < 1e-3 ) return;
	gx = - gx / g;
	gz = - gz / g;
	const s = Math.sin( x * 12.9898 + z * 78.233 ) * 43758.5453;
	const r = s - Math.floor( s );
	const near = 1 - Math.min( 1, Math.max( 0, ( here - 1.5 ) / ( LEAN_REACH - 1.5 ) ) );
	const angle = Math.min( 0.72, gain * near * near * ( 3 - 2 * near ) * ( 0.16 + 0.6 * r ) ) * ( r < 0.12 ? 0.15 : 1 );
	if ( angle < 0.02 ) return;
	const sn = Math.sin( angle / 2 );
	const x1 = gz * sn;
	const z1 = - gx * sn;
	const w1 = Math.cos( angle / 2 );
	const x2 = quat.x, y2 = quat.y, z2 = quat.z, w2 = quat.w;
	quat.set(
		w1 * x2 + x1 * w2 - z1 * y2,
		w1 * y2 - x1 * z2 + z1 * x2,
		w1 * z2 + x1 * y2 + z1 * w2,
		w1 * w2 - x1 * x2 - z1 * z2
	);

}
