# Import local LoRA weights into Core storage

The desktop file picker passes an absolute path and an installed base model to the loopback control API. Core inspects a staged copy, compares declared checkpoint metadata when available, and registers the validated weights by SHA-256. A local inventory entry stores its filename and source. Existing Hugging Face records keep their published provenance. When the checkpoint has no identifiable repository, local compatibility is scoped to the selected installation and its signature.

Import and selection are distinct operations. Import never reloads a session. Removing an imported adapter removes the managed copy and clears its selections. The user owns the original.
