//! The bench's canvas, drawn with WebGL2: a scene's triangles lit from
//! above (both faces), its lines unlit, under the bench's camera
//! (scene.rs), turned by dragging; a preset dropped on it goes to the
//! contestant on that side. Without WebGL2 it says so and draws
//! nothing.

use std::cell::RefCell;
use std::rc::Rc;

use microscope::turning::{turn, Angle};
use wasm_bindgen::JsCast;
use web_sys::{DragEvent, HtmlCanvasElement, PointerEvent, WebGl2RenderingContext as GL, WebGlBuffer, WebGlProgram, WebGlUniformLocation};
use yew::prelude::*;

use crate::scene::{camera, Mesh};

const VS: &str = "#version 300 es
in vec3 pos;
in vec3 nrm;
in vec3 col;
uniform mat4 mvp;
uniform float lit;
out vec3 v;
void main() {
  gl_Position = mvp * vec4(pos, 1.0);
  float d = abs(dot(normalize(nrm + vec3(0.0, 1e-6, 0.0)), normalize(vec3(0.4, 0.85, 0.5))));
  v = lit > 0.5 ? col * (0.5 + 0.5 * d) : col;
}";

const FS: &str = "#version 300 es
precision mediump float;
in vec3 v;
out vec4 o;
void main() { o = vec4(v, 1.0); }";

struct Gpu {
    gl: GL,
    prog: WebGlProgram,
    tri: WebGlBuffer,
    line: WebGlBuffer,
    mvp: WebGlUniformLocation,
    lit: WebGlUniformLocation,
}

fn shader(gl: &GL, kind: u32, src: &str) -> Option<web_sys::WebGlShader> {
    let s = gl.create_shader(kind)?;
    gl.shader_source(&s, src);
    gl.compile_shader(&s);
    gl.get_shader_parameter(&s, GL::COMPILE_STATUS).as_bool().unwrap_or(false).then_some(s)
}

fn setup(canvas: &HtmlCanvasElement) -> Option<Gpu> {
    let gl: GL = canvas.get_context("webgl2").ok()??.dyn_into().ok()?;
    let prog = gl.create_program()?;
    gl.attach_shader(&prog, &shader(&gl, GL::VERTEX_SHADER, VS)?);
    gl.attach_shader(&prog, &shader(&gl, GL::FRAGMENT_SHADER, FS)?);
    for (i, n) in ["pos", "nrm", "col"].iter().enumerate() {
        gl.bind_attrib_location(&prog, i as u32, n);
    }
    gl.link_program(&prog);
    if !gl.get_program_parameter(&prog, GL::LINK_STATUS).as_bool().unwrap_or(false) {
        return None;
    }
    let mvp = gl.get_uniform_location(&prog, "mvp")?;
    let lit = gl.get_uniform_location(&prog, "lit")?;
    Some(Gpu { tri: gl.create_buffer()?, line: gl.create_buffer()?, gl, prog, mvp, lit })
}

fn draw(g: &Gpu, mesh: &Mesh, a: Angle, w: f64, h: f64) {
    let gl = &g.gl;
    gl.viewport(0, 0, w as i32, h as i32);
    gl.clear_color(1.0, 1.0, 1.0, 1.0);
    gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);
    gl.enable(GL::DEPTH_TEST);
    gl.use_program(Some(&g.prog));
    gl.uniform_matrix4fv_with_f32_array(Some(&g.mvp), false, &camera(a, w, h));
    let data = |v: &[f32]| js_sys::Float32Array::from(v);
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(&g.tri));
    gl.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &data(&mesh.tri), GL::DYNAMIC_DRAW);
    for i in 0..3 {
        gl.enable_vertex_attrib_array(i);
        gl.vertex_attrib_pointer_with_i32(i, 3, GL::FLOAT, false, 36, 12 * i as i32);
    }
    gl.uniform1f(Some(&g.lit), 1.0);
    gl.draw_arrays(GL::TRIANGLES, 0, (mesh.tri.len() / 9) as i32);
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(&g.line));
    gl.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &data(&mesh.line), GL::DYNAMIC_DRAW);
    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, 24, 0);
    gl.vertex_attrib_pointer_with_i32(2, 3, GL::FLOAT, false, 24, 12);
    gl.disable_vertex_attrib_array(1);
    gl.vertex_attrib3f(1, 0.0, 1.0, 0.0);
    gl.uniform1f(Some(&g.lit), 0.0);
    gl.draw_arrays(GL::LINES, 0, (mesh.line.len() / 6) as i32);
    // The overlay: lines over everything (a path under its surface still shows).
    gl.disable(GL::DEPTH_TEST);
    gl.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &data(&mesh.over), GL::DYNAMIC_DRAW);
    gl.draw_arrays(GL::LINES, 0, (mesh.over.len() / 6) as i32);
}

#[derive(Properties, PartialEq)]
pub struct BenchProps {
    pub mesh: Rc<Mesh>,
    pub label: AttrValue,
    /// A preset's name dropped on side 0 (A, the left half) or 1 (B).
    pub on_drop: Callback<(usize, String)>,
}

/// The canvas's size in pixels.
pub const W: f64 = 760.0;
pub const H: f64 = 420.0;

#[function_component(Bench)]
pub fn bench(p: &BenchProps) -> Html {
    let canvas = use_node_ref();
    let gpu: Rc<RefCell<Option<Option<Gpu>>>> = use_mut_ref(|| None);
    let angle = use_state(|| Angle { yaw: 0.0, pitch: 0.45 });
    let drag = use_mut_ref(|| None::<(f64, f64)>);
    let failed = use_state(|| false);
    {
        let (canvas, gpu, mesh, a, failed) = (canvas.clone(), gpu.clone(), p.mesh.clone(), *angle, failed.clone());
        use_effect(move || {
            if let Some(c) = canvas.cast::<HtmlCanvasElement>() {
                let mut g = gpu.borrow_mut();
                if g.is_none() {
                    *g = Some(setup(&c));
                    if g.as_ref().is_some_and(Option::is_none) {
                        failed.set(true);
                    }
                }
                if let Some(Some(g)) = g.as_ref() {
                    draw(g, &mesh, a, W, H);
                }
            }
            || ()
        });
    }
    let down = {
        let drag = drag.clone();
        Callback::from(move |e: PointerEvent| {
            if let Some(t) = e.target().and_then(|t| t.dyn_into::<web_sys::Element>().ok()) {
                let _ = t.set_pointer_capture(e.pointer_id());
            }
            *drag.borrow_mut() = Some((e.client_x() as f64, e.client_y() as f64));
        })
    };
    let moved = {
        let (drag, angle) = (drag.clone(), angle.clone());
        Callback::from(move |e: PointerEvent| {
            let last = *drag.borrow();
            if let Some((x, y)) = last {
                let (nx, ny) = (e.client_x() as f64, e.client_y() as f64);
                angle.set(turn(*angle, nx - x, ny - y));
                *drag.borrow_mut() = Some((nx, ny));
            }
        })
    };
    let up = {
        let drag = drag.clone();
        Callback::from(move |_: PointerEvent| *drag.borrow_mut() = None)
    };
    let over = Callback::from(|e: DragEvent| e.prevent_default());
    let dropped = {
        let on_drop = p.on_drop.clone();
        Callback::from(move |e: DragEvent| {
            e.prevent_default();
            let name = e.data_transfer().and_then(|d| d.get_data("text/plain").ok()).unwrap_or_default();
            let rect = e.target().and_then(|t| t.dyn_into::<web_sys::Element>().ok()).map(|t| t.get_bounding_client_rect());
            let side = match rect {
                Some(r) if (e.client_x() as f64) >= r.left() + r.width() / 2.0 => 1,
                _ => 0,
            };
            if !name.is_empty() {
                on_drop.emit((side, name));
            }
        })
    };
    html! {
        <div>
            <canvas ref={canvas} width={W.to_string()} height={H.to_string()} role="img" aria-label={p.label.clone()}
                style="max-width: 100%; touch-action: none; cursor: grab; border: 1px solid #ddd; border-radius: 6px"
                onpointerdown={down} onpointermove={moved} onpointerup={up.clone()} onpointercancel={up}
                ondragover={over} ondrop={dropped} />
            if *failed {
                <p class="note">{"This browser gives the page no WebGL2, so the bench cannot be drawn here; everything else on the page works."}</p>
            }
        </div>
    }
}
