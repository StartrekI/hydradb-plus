// Tokio's worker and blocking threads otherwise get std's 2 MiB default, which
// RUST_MIN_STACK raises only when the process happens to be launched with it.
const MIN_THREAD_STACK_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn build() -> std::io::Result<tokio::runtime::Runtime> {
    let requested = std::env::var("RUST_MIN_STACK").ok();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(thread_stack_bytes(requested.as_deref()))
        .build()
}

fn thread_stack_bytes(requested: Option<&str>) -> usize {
    requested
        .and_then(|bytes| bytes.parse().ok())
        .map_or(MIN_THREAD_STACK_BYTES, |bytes: usize| {
            bytes.max(MIN_THREAD_STACK_BYTES)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_larger_rust_min_stack_is_honoured_and_a_smaller_one_never_shrinks_the_floor() {
        assert_eq!(thread_stack_bytes(None), MIN_THREAD_STACK_BYTES);
        assert_eq!(thread_stack_bytes(Some("33554432")), 33_554_432);
        assert_eq!(thread_stack_bytes(Some("1048576")), MIN_THREAD_STACK_BYTES);
        assert_eq!(
            thread_stack_bytes(Some("not a number")),
            MIN_THREAD_STACK_BYTES
        );
    }
}
