fn main() {
    console_error_panic_hook::set_once();
    yew::Renderer::<model_lab_web::app::App>::new().render();
}
