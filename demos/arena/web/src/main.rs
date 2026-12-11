fn main() {
    console_error_panic_hook::set_once();
    yew::Renderer::<arena_web::app::App>::new().render();
}
