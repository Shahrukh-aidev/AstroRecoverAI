# AstroRecoverAI: validity-mask side-channel protocol

## Decision

The primary restoration model keeps the three-channel input `[Y, R, V]`.
`V` is not treated as information the receiver magically knows: it is sent as
an explicit, reliable side-channel metadata packet. `R` is built from the receiver's actual chunk-arrival record. In the current
experiment, `received_chunk_ids` are simulated as the complement of the seeded
lost chunk IDs; the mask builder consumes those received IDs just as a live
receiver would consume its arrival log.

## Packet format

`astrorecover.transmission.validity_metadata` serializes one 2D binary mask as:

- fixed header: magic `ARVM`, protocol version, bit order, height, width,
  UTF-8 observation/patch identifier length, payload length and CRC32;
- UTF-8 observation/patch identifier;
- row-major, little-bit-order packed mask payload (`numpy.packbits`).

The CRC32 detects accidental corruption only. It does not authenticate the
sender. A real deployment would require authenticated/encrypted transport.
The decoder rejects wrong identifiers, unsupported versions, invalid lengths
and corrupted payloads.

For an HxW mask, raw payload size is `ceil(H*W/8)` bytes. The communication
cost must use the exact serialized packet size (`len(packet)`), including its
header and identifier.

## Training versus observation-level byte accounting

The HAGS patch dataset serializes and deserializes each sampled patch mask to
exercise the receiver-side metadata contract. This is a training/simulation
round-trip, not a claim that a real system sends a fresh validity map for every
training patch.

For an evaluated full observation, serialize its full-resolution validity map
once, bind it to the observation identifier, and charge that packet once:

```python
packet = serialize_validity_mask(full_valid_mask, image_id=fits_filename)
valid_at_receiver = deserialize_validity_mask(
    packet, expected_image_id=fits_filename
)
metadata_bytes = len(packet)
```

Do not multiply full-observation metadata bytes by the number of extracted
patches. The two-channel ablation still receives/transports `V` as metadata so
the receiver can preserve invalid areas; it simply does not feed `V` into the
neural network.

## Receiver assembly

`assemble_validity_aware_reconstruction` applies this rule in normalized SCI
space (or another consistently defined image space):

- valid and received: preserve the received value exactly;
- valid and missing: insert the model prediction;
- originally invalid: write NaN by default and return the validity mask
  separately. Do not interpret the fill value as a scientific measurement.

The final FITS writer must preserve the validity mask and relevant original
headers/WCS. This helper does not itself write FITS files or restore WCS.

## Communication accounting

`compute_communication_cost` includes:

`total transmitted = first-pass image bytes + validity packet bytes + control bytes + retransmission bytes`.

The first-pass image bytes count every chunk sent, including chunks that are
lost in the simulated channel. Retransmission bytes are additional sends.
The full-retransmission reference requests every initially missing chunk.
Report both total transmitted bytes and the retransmission-only savings; the
latter isolates the policy's effect because first-pass bytes and validity
metadata are common to the compared policies.

By default the helper assumes raw fixed-size pixel payloads (HAGS SCI float32:
4 bytes/pixel, one channel). If the transmitted chunk encoding is compressed
or variable-length, pass exact per-chunk encoded sizes through
`chunk_payload_bytes`. FITS container headers, framing, acknowledgements and
other network overhead are not automatically inferred; add them through
`control_bytes` or exact chunk payload sizes. State the accounting boundary in
all reported tables.

## Primary and ablation configs

- `configs/hags_v2_validity_sidechannel.yaml`: primary `[Y,R,V]` input.
- `configs/hags_v2_unet_no_v_ablation.yaml`: ablation `[Y,R]` input while
  retaining the same `V` metadata transport, loss mask, split, samples and
  byte-accounting rules.

Train the primary first. Run the ablation only after E1 has a validated baseline
and use the same seeds, splits, patches, missing masks and evaluation protocol.


## Full-observation Dataset integration

The Dataset consumes one validity packet per original FITS observation. Packet
paths in `manifest.csv` are relative to that manifest's directory. The packet
is SHA256-checked and CRC32-checked when loaded, then only the requested patch
rectangle is unpacked from the bit-packed payload. The resulting crop is
compared against the SCI/WHT crop as a consistency check. A bounded process-local
LRU retains at most eight compact packet payloads; full-resolution Boolean masks
are not retained for every observation.

The communication baseline script reports no-retransmission and
full-retransmission reference cases. SCI payload bytes are modeled as
uncompressed float32 values. Control bytes default to zero until the application
request/acknowledgement framing is specified; that limitation must be stated in
reported results. Validity metadata is counted once per original observation.
