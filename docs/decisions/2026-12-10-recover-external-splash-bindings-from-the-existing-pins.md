# Recover external Splash bindings from the existing pins

- Date: 2026-12-10
- Status: Accepted

Desktop asks the core for a relocation plan using the exact launch ID and
current fingerprint. The core changes the target and vision paths beneath a
canonical local folder, using each file's saved relative path. The draft and
adapter keep their existing paths.

The normal preparation operation verifies every pin before replacing the
binding. A stale fingerprint, an escaped path or changed bytes cannot switch
the installed binding. A successful relocation preserves its launch ID and
does not transfer or remove the external files.
