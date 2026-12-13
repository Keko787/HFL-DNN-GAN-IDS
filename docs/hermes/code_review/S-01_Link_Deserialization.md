# Unpickling of network bytes in the HERMES links: reachability and fix (13 Dec 2026)

Follows up review finding [S-01](../../overview/00_Critical_Problem_Areas.md#s-01), which covered the
cloud link only, and the 13 Dec 2026 review's note on `tcp_rf_link.py` and `urllib` in
`cloud_link.py`.

## Where network bytes reached `pickle.loads`

| Receiver | Code path | Who can send it |
|---|---|---|
| Mule, RF server (`TCPRFLinkServer`) | `_spawn_reader` → `wire.recv_message` → `decode_message` → `pickle.loads` on the **first frame of every accepted connection**, before the registration type or `link_token` is checked; then every later frame in `_reader_loop` | Anyone who can open a TCP connection to `MuleConfig.rf_host:rf_port` |
| Cluster, dock server (`TCPDockLinkServer`) | Same pattern: `_spawn_reader` first frame, then `_reader_loop` | Anyone who can connect to `ClusterConfig.dock_host:dock_port` |
| Device, RF client (`TCPRFLinkClient`) | `_reader_loop` and `_await_ack` | Whatever answers at `mule_rf_host:mule_rf_port`: the mule, a process that bound the port after the mule exited (Amendment 10 describes this), or anyone on the path (plain TCP) |
| Mule, dock client (`TCPDockLinkClient`) | `_reader_loop` | Whatever answers at `dock_host:dock_port`, or anyone on the path |
| Cluster, cloud link (`HTTPCloudLink.poll_refinement`) | `pickle.loads(resp.read())` | Whatever answers at `ClusterConfig.tier3_url` (plain HTTP unless `https`), or anyone on the path |
| Tier-3 mock (`MockTier3Server`, tests and demos) | `pickle.loads` of a POST body | Anyone who can reach its port (binds `127.0.0.1` by default) |

`hermes/processes/` has no deserialization of its own: the processes build these links
from their configs (`mule.py:608` RF server, `mule.py:613` dock client, `cluster.py:598`
dock server, `cluster.py:694` cloud link, `device.py:171` RF client). Exp 1 uses its own
JSON protocol and does not unpickle.

The frame header (`HRMS` magic, version, length) is checked before the body is decoded, so
an HTTP request (a browser on the same machine, say) never reaches the decoder: its first
bytes are a method name. A raw TCP client can write the header in one line.

## Where the sockets bind, by setup

| Setup | Bind addresses | Reachable by an untrusted peer? |
|---|---|---|
| Exp 4 and Exp 5 recorded runs (`experiments/exp4/topology_builder.py`) | `rf_host` and `dock_host` hard-coded to `127.0.0.1`, ephemeral ports; devices use the default `mule_rf_host = 127.0.0.1` | Only from the same machine. Any local process or local user can connect to a loopback port (Windows does not separate loopback by user). On a single-user workstation that is low risk; on a shared host it is code execution in another user's experiment processes. |
| Multi-process runs (`MultiProcessOrchestrator`) | Whatever the `TopologyConfig` says; the defaults are `127.0.0.1` | Same machine only with the defaults. A config with routable hosts makes it the testbed case below. |
| AERPAW (Runbook §6) | The Runbook tells the operator to put each AVN's **routable** IP in `cluster.dock_host` and `mule.rf_host` | Yes, from any host that can route to the AVN. AERPAW blocks inbound traffic from outside the testbed, so that is other hosts inside it (other nodes, other experiments, a compromised node) rather than the internet. |
| Chameleon (Tier-3, or HERMES roles on Chameleon nodes) | Routable or floating IPs; Exp 1's Chameleon config binds `0.0.0.0` | Yes, possibly from the internet, unless a security group or host firewall blocks the port. I did not check Chameleon's current defaults. |
| Cloud link (any setup with `tier3_url` set; Exp 5 leaves it unset) | Outbound only | Yes: whoever controls the Tier-3 server, or anyone on the path, since the default is plain HTTP. |

Conclusion: the recorded experiments ran with loopback-only sockets, so only processes on
the same machine could reach the unpickling. The testbed setups the code is written for
(AERPAW, Chameleon, a real Tier-3) put the same code on routable addresses, where one
crafted frame from any host that can connect would run code in the mule or cluster
process. That made it worth fixing rather than documenting.

## The fix (branch `tcp-link-safe-wire`)

* `hermes/transport/safe_unpickle.py`: a restricted unpickler. It builds only plain
  containers and scalars, the HERMES message types (every dataclass and Enum defined in a
  `hermes.types` module, plus the links' registration classes and the dock's clock
  marker), and numpy arrays and scalars of plain dtypes (bool, int, uint, float, complex,
  fixed-width bytes and text). Anything else raises `UnsafePayloadError` naming what it
  refused.
* numpy's own pickle helpers are not called. numpy trusts the flags in a pickled dtype's
  state (a crafted pickle can give a structured dtype with an object field flags that say
  "no objects"), and `np.ndarray(shape, object, buffer)` builds an object array from raw
  bytes. Both let a frame make numpy read object pointers from attacker bytes. The
  decoder rebuilds a dtype from its type code and byte order only, and an array from a
  byte buffer whose length must match its shape.
* It uses the pure-Python `pickle._Unpickler`, so it can also check the opcodes that
  change objects: state may be set only on instances of the message types, and items
  added only to plain lists, dicts and sets. A frame cannot set an attribute on a class.
* An independent adversarial review of the decoder (13 Dec 2026) found no way past the
  allow-list. Its smaller findings are fixed: a dtype or array placeholder copied out of
  the memo before its state arrived could stay in the result, `bytearray(n)` and numpy
  `scalar(dtype)` with no data could allocate memory the frame did not carry, and dtypes
  in this host's byte order were labelled `<` instead of `=`.
* `wire.decode_message` uses it. A refused frame is logged as a warning and raises
  `WireError`, which every link already treats as the peer going away: the server drops
  that connection and keeps serving others; a client marks its link down.
* `cloud_link.py`: refinement bodies and the mock's partials use the same decoder, and a
  refinement must be a `GeneratorRefinement`. `HTTPCloudLink` refuses a `base_url` that is
  not `http`/`https` (`urllib.request.urlopen` also opens `file:` and `ftp:` URLs), and
  quotes `cluster_id` into one path segment.

### What stays the same

* **Bytes on the wire.** Senders are unchanged (`pickle.dumps` at `HIGHEST_PROTOCOL`), so
  every frame is byte-for-byte what it was; `test_the_frame_body_is_still_plain_pickle_at_the_highest_protocol`
  pins it for every message type.
* **Decoded values.** Each message type decodes to what `pickle.loads` gave: same types,
  values, dtypes, byte order, C/F order, writeable flag, and shared arrays stay shared
  (`test_a_message_decodes_as_plain_pickle_did`).
* **Timing, nearly.** Decoding a 110 KB `DiscPush` takes about 150 µs instead of 12 µs
  (13 Dec 2026, this Windows host, Python 3.11, numpy 1.26); almost all of the difference
  is the pure-Python opcode loop. It runs in the links' reader threads, once per frame.
  That is far below the channel-emulator delays and session lengths the results depend on,
  but it is a change: flag it if bit-exact timing is ever claimed.

### What it does not do

* **No peer authentication.** A peer that can connect can still send well-formed messages:
  register under another device's id (which replaces that device's socket), send fake
  gradients or UP bundles. `link_token` exists (Amendment 10, off by default) but travels
  in clear text. Closing that needs an authenticated channel (TLS with client
  certificates, or an HMAC over each frame with a shared key); either changes frame sizes,
  so it is a decision for the experiment owner.
* **No checks on field values.** A message type is rebuilt from its pickled `__dict__`, as
  plain pickle does, so `__post_init__` does not run and a frozen dataclass's fields are
  whatever the frame says (a `MissionSlice` with duplicate ids, an `UpBundle` whose parts
  name another mule). Receivers that rely on those invariants must check them.
* **No confidentiality.** Plain TCP and, by default, plain HTTP.
* **Resource use.** A peer can still send frames up to `MAX_FRAME_BYTES` (256 MiB). Arrays
  and numpy scalars are now sized by the bytes actually received, and `bytearray(n)` cannot
  be called, so a frame can no longer ask for more memory than it carries.
* **Types outside the message set are refused**: object, structured and datetime arrays,
  ndarray subclasses (`np.matrix`, `np.memmap`), and bare `np.dtype` objects. None appears
  in HERMES traffic: the full unit and integration suites, which run the real-process
  topologies, pass with the decoder in place. A new wire type added in `hermes.types` is
  allowed automatically; one added elsewhere must be listed in
  `safe_unpickle._TRANSPORT_TYPES`.
