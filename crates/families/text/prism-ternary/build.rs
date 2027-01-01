//! Generates declarations for every Metal kernel owned by `prism-ternary`
//! from its `.metal` files; see `metal-kernel-declarations`.

fn main() {
    metal_kernel_declarations::run_kernel_declarations_build_script();
}
