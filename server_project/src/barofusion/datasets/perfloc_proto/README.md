# PerfLoc protobuf provenance

The six files in `schema/` are byte-for-byte copies of the Protocol Buffer
definitions distributed in NIST's `Protocol_Buffers.zip`. They are versioned so
the parser is reproducible without putting any large raw dataset file in Git.
The upstream files omit a `syntax` declaration; the compiler therefore uses the
legacy proto2 default, which matches the optional-field schema.

## Generation environment

- isolated code-generation environment:
  `/root/autodl-tmp/tooling/perfloc-protoc-1.83.0`;
- `grpcio-tools==1.83.0`;
- bundled `libprotoc 35.1`;
- code-generation and runtime `protobuf==7.35.1`;
- system `protoc 3.12.4` was inspected but was not used because its generated
  Python was incompatible with the project runtime.

Generation command, run from the project root:

```bash
cd src/barofusion/datasets/perfloc_proto/schema
/root/autodl-tmp/tooling/perfloc-protoc-1.83.0/bin/python \
  -m grpc_tools.protoc --proto_path=. --python_out=.. *.proto
```

## Official schema SHA-256

| File | SHA-256 |
| --- | --- |
| `cellular_data.proto` | `fa4fd8500be4a063bd24fbc7260888da22e2db00b970e6425bd9b9668b2d225b` |
| `dot_data.proto` | `a8bbee02c2e958e17322d7453c30a9df0e57887f884afd60397b737ef5eb4edf` |
| `gps_data.proto` | `ac68814d6ab8e5c40c0df05e5f70ae68d5dd55a3d87023d28ffb6a94dc1efdfa` |
| `meta_data.proto` | `65add4b812e68d977d6e42fa4b2ac5667da0efe3edc20c045504459e4186dfb7` |
| `sensor_data.proto` | `35abdbb9e02d7da098550f4a5401fa7cf9619c3cd2bf1637750afbaed355413b` |
| `wifi_data.proto` | `7f2db470b64dde8d44266bf7b20db6497e7d7f40a95b415e7c00d5b66b6b7abb` |

The audit manifest repeats the hashes and tool versions for each Phase 2 run.
