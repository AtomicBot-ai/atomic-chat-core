# Route Splash by exact binding

- Date: 2026-12-10
- Status: Accepted

A public model ID can identify several Splash bindings, even when their variant IDs match. The desktop snapshot includes a launch ID derived from the public ID, variant and exact owner. It is independent of the preparation fingerprint, so an address stays valid across restart or replacement of that binding.

Core uses the launch ID for the session, capabilities and lifecycle. The private gateway translates it to the model name announced by the bundled server. The public model name can still address the running session. An ambiguous cold launch by public name requires an owner or a launch ID. Maintenance uses the binding identity so an inactive sibling cannot stop another owner's session.
