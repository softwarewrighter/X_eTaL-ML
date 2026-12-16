//! The 3D bench's geometry, nothing of the browser: triangle meshes
//! (each vertex a position, a normal and a color) and line sets (each
//! vertex a position and a color), built from what the page knows (the
//! layers' widths and weights, a loss surface, the paths), and the
//! camera's matrices. `gl` draws them with WebGL2; this is tested
//! natively.
//!
//! Space: x to the right, y up, z toward the viewer; a scene is built
//! to fit about -1 .. 1 in x and z, its heights in 0 .. 1.

use microscope::turning::Angle;

/// Triangles: 9 floats a vertex (position, normal, color), three
/// vertices a triangle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub tri: Vec<f32>,
    /// Lines: 6 floats a vertex (position, color), two a segment.
    pub line: Vec<f32>,
    /// Lines drawn over everything else, as `line`.
    pub over: Vec<f32>,
}

pub type V3 = [f32; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: V3) -> V3 {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if n > 0.0 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 1.0, 0.0]
    }
}

impl Mesh {
    /// A triangle, its normal from its winding (counterclockwise seen
    /// from the front).
    pub fn triangle(&mut self, a: V3, b: V3, c: V3, color: V3) {
        let n = unit(cross(sub(b, a), sub(c, a)));
        for p in [a, b, c] {
            self.tri.extend_from_slice(&p);
            self.tri.extend_from_slice(&n);
            self.tri.extend_from_slice(&color);
        }
    }

    pub fn quad(&mut self, a: V3, b: V3, c: V3, d: V3, color: V3) {
        self.triangle(a, b, c, color);
        self.triangle(a, c, d, color);
    }

    /// A box from its low corner lo to its high corner hi.
    pub fn cuboid(&mut self, lo: V3, hi: V3, color: V3) {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        let p = |x, y, z| [x, y, z];
        self.quad(p(x0, y1, z0), p(x0, y1, z1), p(x1, y1, z1), p(x1, y1, z0), color); // top
        self.quad(p(x0, y0, z0), p(x1, y0, z0), p(x1, y0, z1), p(x0, y0, z1), color); // bottom
        self.quad(p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1), color); // front
        self.quad(p(x1, y0, z0), p(x0, y0, z0), p(x0, y1, z0), p(x1, y1, z0), color); // back
        self.quad(p(x0, y0, z0), p(x0, y0, z1), p(x0, y1, z1), p(x0, y1, z0), color); // left
        self.quad(p(x1, y0, z1), p(x1, y0, z0), p(x1, y1, z0), p(x1, y1, z1), color); // right
    }

    pub fn segment(&mut self, a: V3, b: V3, color: V3) {
        for p in [a, b] {
            self.line.extend_from_slice(&p);
            self.line.extend_from_slice(&color);
        }
    }

    /// A path through the points, one segment between each two.
    pub fn path(&mut self, pts: &[V3], color: V3) {
        for w in pts.windows(2) {
            self.segment(w[0], w[1], color);
        }
    }

    /// A small marker: three crossed segments.
    pub fn marker(&mut self, p: V3, r: f32, color: V3) {
        self.segment([p[0] - r, p[1], p[2]], [p[0] + r, p[1], p[2]], color);
        self.segment([p[0], p[1] - r, p[2]], [p[0], p[1] + r, p[2]], color);
        self.segment([p[0], p[1], p[2] - r], [p[0], p[1], p[2] + r], color);
    }

    /// Another mesh's triangles and lines added.
    pub fn add(&mut self, o: &Mesh) {
        self.tri.extend_from_slice(&o.tri);
        self.line.extend_from_slice(&o.line);
        self.over.extend_from_slice(&o.over);
    }

    /// The lines moved to the overlay, drawn over everything.
    pub fn overlaid(mut self) -> Mesh {
        self.over.append(&mut self.line);
        self
    }

    pub fn triangles(&self) -> usize {
        self.tri.len() / 27
    }

    pub fn segments(&self) -> usize {
        (self.line.len() + self.over.len()) / 12
    }
}

/// A color from "#rrggbb", each part in 0 .. 1.
pub fn rgb(hex: &str) -> V3 {
    let h = hex.trim_start_matches('#');
    let c = |i: usize| u8::from_str_radix(h.get(i..i + 2).unwrap_or("00"), 16).unwrap_or(0) as f32 / 255.0;
    [c(0), c(2), c(4)]
}

/// The diverging color of v in -1 .. 1: blue below 0, white at 0, red
/// above (clamped).
pub fn diverging(v: f32) -> V3 {
    let t = v.clamp(-1.0, 1.0);
    let (blue, white, red) = ([0.23, 0.44, 0.83], [0.96, 0.96, 0.96], [0.84, 0.30, 0.22]);
    let mix = |a: V3, b: V3, s: f32| [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
    if t < 0.0 {
        mix(white, blue, -t)
    } else {
        mix(white, red, t)
    }
}

/// The sequential color of t in 0 .. 1: pale to dark violet.
pub fn sequential(t: f32) -> V3 {
    let t = t.clamp(0.0, 1.0);
    [0.93 - 0.55 * t, 0.92 - 0.75 * t, 0.97 - 0.42 * t]
}

/// A height field: the rows x cols values as a surface over the
/// rectangle (x0 .. x0 + w, -d/2 .. d/2), a value v at height base + v *
/// lift, colored by color(v). Row 1 at the back.
pub struct Field<'a> {
    pub values: &'a [f64],
    pub rows: usize,
    pub cols: usize,
    pub x0: f32,
    pub w: f32,
    pub d: f32,
    pub base: f32,
    pub lift: f32,
}

pub fn field(f: &Field, color: &dyn Fn(f64) -> V3) -> Mesh {
    let mut m = Mesh::default();
    if f.rows < 2 || f.cols < 2 || f.values.len() < f.rows * f.cols {
        return m;
    }
    let at = |r: usize, c: usize| -> V3 {
        let v = f.values[r * f.cols + c];
        let v = if v.is_finite() { v } else { 0.0 };
        [f.x0 + f.w * c as f32 / (f.cols - 1) as f32, f.base + f.lift * v as f32, -f.d / 2.0 + f.d * r as f32 / (f.rows - 1) as f32]
    };
    let col = |r: usize, c: usize| color(f.values[r * f.cols + c]);
    for r in 0..f.rows - 1 {
        for c in 0..f.cols - 1 {
            let k = col(r, c);
            // Counterclockwise seen from above: back-left, front-left, front-right.
            m.triangle(at(r, c), at(r + 1, c), at(r + 1, c + 1), k);
            m.triangle(at(r, c), at(r + 1, c + 1), at(r, c + 1), k);
        }
    }
    m
}

/// The largest magnitude of the finite values (1 when there are none).
pub fn reach(v: &[f64]) -> f64 {
    let m = v.iter().filter(|x| x.is_finite()).fold(0.0f64, |a, &x| a.max(x.abs()));
    if m > 0.0 {
        m
    } else {
        1.0
    }
}

/// A 4 x 4 matrix, column-major as WebGL takes it.
pub type M4 = [f32; 16];

pub fn mul(a: &M4, b: &M4) -> M4 {
    let mut m = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            m[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    m
}

/// A perspective projection: the vertical field of view fov (radians),
/// the width over the height, the near and far planes.
pub fn perspective(fov: f32, aspect: f32, near: f32, far: f32) -> M4 {
    let f = 1.0 / (fov / 2.0).tan();
    let nf = 1.0 / (near - far);
    [f / aspect, 0.0, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, (far + near) * nf, -1.0, 0.0, 0.0, 2.0 * far * near * nf, 0.0]
}

/// The view from an orbit: the camera at distance dist from the middle,
/// turned by the angle's yaw (about y) and pitch (up from the ground),
/// looking at the middle.
pub fn orbit(a: Angle, dist: f32) -> M4 {
    let (yaw, pitch) = (a.yaw as f32, a.pitch as f32);
    let eye = [dist * pitch.cos() * yaw.sin(), dist * pitch.sin(), dist * pitch.cos() * yaw.cos()];
    look_at(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
}

pub fn look_at(eye: V3, at: V3, up: V3) -> M4 {
    let f = unit(sub(at, eye));
    let s = unit(cross(f, up));
    let u = cross(s, f);
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    [s[0], u[0], -f[0], 0.0, s[1], u[1], -f[1], 0.0, s[2], u[2], -f[2], 0.0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0]
}

/// A point through a matrix, divided by w: clip space.
pub fn apply(m: &M4, p: V3) -> V3 {
    let v = [p[0], p[1], p[2], 1.0];
    let o: Vec<f32> = (0..4).map(|r| (0..4).map(|k| m[k * 4 + r] * v[k]).sum()).collect();
    [o[0] / o[3], o[1] / o[3], o[2] / o[3]]
}

/// The bench's camera for a canvas of width w and height h, turned by a.
pub fn camera(a: Angle, w: f64, h: f64) -> M4 {
    mul(&perspective(0.75, (w / h.max(1.0)) as f32, 0.1, 30.0), &orbit(a, 3.6))
}

/// The middle of a centered range of n items of pitch p: item i's
/// offset.
pub fn spread(i: usize, n: usize, p: f32) -> f32 {
    (i as f32 - (n as f32 - 1.0) / 2.0) * p
}
