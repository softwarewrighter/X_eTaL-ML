fn main() {
    console_error_panic_hook::set_once();
    yew::Renderer::<muon_vs_adamw_web::app::App>::new().render();
}
