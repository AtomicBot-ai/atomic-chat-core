# Launch Splash with the pinned adapter directory

- Date: 2026-12-10
- Status: Accepted

Splash 1.8 resolves the loop adapter from the folder containing its JSON and
safetensors pair. Atomic Chat preserves the pinned relative paths in the
preparation cache, including subdirectories such as `mlx/default_t2`.

The descriptor check requires the two expected files in one directory.
Launch derives the local argument from that same directory inside the
prepared cache. Existing correctly prepared variants retain their files,
fingerprint and launch ID.
