# Splash 1.8.0 fixtures

`manifest.json` is the conf manifest at `febdfd4c014acf624577eb91b596be66dab3694a` in atomic-chat-conf.
`catalog-collection.json` is the `splash-models` collection from the same commit, limited to the
Flash-Next MLX profile, both Qwen4 shared PLE variants and their pinned sources. Tests compare release
and source identities, path/role mappings and compatibility outcomes. Timestamps, JSON ordering and
formatting have no contract significance.

The HTTP readiness and serve-record test objects follow Splash `9075511356aaa9e16cd5efcc52b75aff50b16e06`.
The compiled-binary scenario supplies a fake server implementing those shapes. Real model inference
qualification is tracked independently in OpenSpec.
