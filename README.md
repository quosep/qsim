# Quosep QSim

CPU quantum simulation backends for Quosep.

## Dynamic classical control

The reference trajectory runner and CPU stabilizer backend support QCI 0.4.0 `dynamic.classical_if`. They evaluate boolean conditions against the current classical register and execute only the selected operation block. Supported conditions include bit reads, little-endian bit-slice equality, boolean literals, NOT, AND, OR, and XOR. Both branches are checked during backend preflight, even though only one branch executes in a given shot. Measurement diagnostics use stable static preorder operation indices that include unselected branches.

## Reference execution

QSim owns the reference execution APIs that were previously part of QCI:

- `run_statevector(&circuit)` executes unitary gates and barriers from the all-zero state and returns the final dense state vector.
- `run_trajectory(&circuit, seed)` executes a seeded trajectory with Z-basis measurement, classical-bit writes, and reset.
- `ExecutionError` and `TrajectoryResult` are QSim execution types, not part of the QCI IR API.

These are correctness-oriented dense reference implementations with exponential state-vector memory requirements. They are intended for small circuits and differential testing, not as the large-circuit performance backend.

## Backend interface

Concrete execution backends implement `ExecutionBackend`, which exposes
borrowed backend capability discovery, reusable preflight validation, and
execution through a shared `ExecutionRequest` / `ExecutionOutput` contract.
Capability declarations for the built-in backends are cached, so discovery
borrows their gate and feature lists without allocating or cloning them. The two implementations are `StabilizerBackend` and
`StateVectorBackend`:

```rust
use quosep_qci::Circuit;
use quosep_qsim::{
    ExecutionBackend, ExecutionMode, ExecutionRequest, ShotOutput, StabilizerBackend,
    StateVectorBackend,
};

let circuit = Circuit::new(2);
let stabilizer = StabilizerBackend;
let capabilities = stabilizer.capabilities();
let trajectory = stabilizer.execute(
    &circuit,
    ExecutionRequest::new(ExecutionMode::Trajectory, 42),
)?;

let counts = stabilizer.execute(
    &circuit,
    ExecutionRequest::new(
        ExecutionMode::Shots {
            shots: 1_000,
            output: ShotOutput::AggregatedCounts,
        },
        42,
    ),
)?;

let reference = StateVectorBackend;
let state = reference.execute(
    &circuit,
    ExecutionRequest::new(ExecutionMode::StateVector, 0),
)?;
```

`ExecutionMode` distinguishes dense state-vector execution, one seeded
trajectory, and multi-shot execution. Multi-shot requests choose either
per-shot diagnostic results or aggregated classical-register counts through
`ShotOutput`. Results retain their semantic shape in `ExecutionOutput`:
state vectors, trajectories, stabilizer results, detailed shot results, and
aggregated counts are distinct variants. `StateVectorBackend` supports the
dense unitary runner and the seeded trajectory reference runner; it currently
rejects multi-shot requests. `StabilizerBackend` supports single trajectories
and both multi-shot output forms, but not dense state-vector execution. The
seed is ignored only by the deterministic state-vector mode. The trait does
not prescribe a shared state representation, scheduler, or device memory
model.

`BackendRegistry` provides explicit, allocation-free lookup and dispatch for
the built-in `cpu.statevector` and `cpu.stabilizer` IDs. It can also own
external implementations registered under validated namespaced `BackendId`
values (for example, `vendor.cuda`). External implementations use the same
`ExecutionBackend` trait and request-preflight contract. Registration order
is enumeration only, never a selection policy.

`ExecutionBackend::validate_request`, `BackendRegistry::validate_request`,
and `BackendRegistry::validate_request_by_id` perform side-effect-free
request-level preflight, including execution-mode-specific constraints,
without executing the circuit or allocating simulator state. Automatic
selection is owned by QPlanner; QSim does not depend on QPlanner.

`backend.validate(&circuit)` runs reusable structural and capability preflight
through the selected `ExecutionBackend`; the underlying
`BackendCapabilities::validate_circuit(&circuit)` remains independently
reusable. Capability declarations include supported gates, maximum gate arity
and control count, controlled-gate support, negative controls, measurement,
reset, and required features. A backend can run this check before allocating
execution state. QPlanner consumes these declarations and request-level
preflight to select a backend without executing the circuit. Control-count limits are expressed as data in the capability
declaration rather than being hard-coded into the generic preflight path.

## Initial stabilizer backend

The first backend is a pure-Rust stabilizer-state simulator using signed Pauli generators. It stores an $n$-generator tableau with $O(n^2)$ bits rather than allocating a $2^n$ state vector. Each generator's X and Z vectors are packed into `u64` words, so bitwise row multiplication and commutation-parity calculations operate a machine word at a time. Tests cover widths on both sides of 64-bit boundaries.

Initial support:

- Clifford gates: I, X, Y, Z, H, S, Sdg, CZ, and SWAP.
- One-control I, X, Y, and Z operations, including negative controls.
- Computational-basis (Z) measurement with state collapse.
- Reset through measurement and conditional X.
- Barriers as state-preserving operations.
- QSim-owned backend capability preflight before execution.

T, Tdg, arbitrary rotations, multi-controlled operations, controlled non-Pauli gates, and dynamic classical conditions are not supported by this backend. Unsupported operations are rejected before simulation starts.

## Reproducibility

Measurement randomness is initialized from a caller-provided 64-bit seed using a local SplitMix64 stream. Replays are deterministic for the same crate version and seed. Cross-version and cross-backend bit-for-bit compatibility is not promised.

## Correctness validation

The test suite includes a randomized differential check against QSim's state-vector reference: 32 reproducibly generated Clifford circuits (2–5 qubits, 24–56 gates each) are sampled for 768 shots each. The observed computational-basis distributions are compared using total variation distance with a fixed test threshold. A separate randomized invariant test checks Hermiticity, pairwise commutation, and generator independence after each generated Clifford operation and each measurement collapse. These checks exercise internal tableau consistency in addition to output-distribution comparison. This is test coverage for the implemented subset, not a proof of correctness for every circuit or every backend operation.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets
```

QSim consumes the QCI-SemVer-identified circuit model from [QCI](https://github.com/quosep/qci).

## Multi-shot execution

Use `StabilizerSimulator::run_shots(&circuit, shots, seed)` to execute independent
shots from the all-zero initial state. QCI structural validation and QSim backend capability
preflight run once per batch; one stabilizer tableau and measurement workspace
are allocated for the batch and reinitialized in place for each independent shot.
Each shot retains its own classical register, measurement list, and generator
diagnostics in the returned ordered `Vec<SimulationResult>`. The measurement
list reserves capacity from the circuit's measurement-operation count before
execution, avoiding incremental growth while recording a shot. A zero-shot batch
returns an empty vector after validating the circuit.

A deterministic SplitMix64 stream derives one seed per shot from the supplied
batch seed. Repeating the same request with the same crate version and seed
replays the same ordered results. This API is synchronous and currently returns
per-shot details rather than aggregated counts.

### Aggregated shot counts

For workloads that only need measurement statistics, use
`StabilizerSimulator::run_shots_counts(&circuit, shots, seed)`. It returns
`ShotCounts`, whose `counts` map is keyed by the complete classical register
(`Vec<bool>`, with index zero as the lowest-index classical bit). The
`probability(&[...])` method returns the empirical probability for an observed
bit string. Unlike `run_shots`, this API does not retain one full
`SimulationResult` per shot. It executes shots sequentially while reusing one stabilizer tableau and one classical-register scratch buffer across shots. The simulator also retains its deterministic-measurement elimination basis and Pauli scratch rows across measurements, reusing allocated basis rows rather than rebuilding the workspace for every deterministic measurement. Basis reduction now advances directly to each row's leading non-identity X/Z bit instead of scanning every tableau column one by one; this skips empty pivot columns while preserving the same full 2n-bit Pauli-space elimination. The completed row-echelon basis is cached across consecutive deterministic measurements because those measurements do not change the stabilizer state. Any non-identity gate, random measurement collapse, or new shot invalidates the cache before it can be reused. It does not construct per-shot `SimulationResult`, measurement diagnostics, or generator strings; a bit-vector key is cloned only when a new distinct outcome is first observed. Parallel execution remains a future optimization.


## QCI data path

QSim consumes QCI's typed Rust IR directly. Circuit validation and simulation do not serialize circuits. State-vector reference execution and seeded trajectory execution are implemented in QSim, alongside the stabilizer backend.

QSim accepts legacy and canonical numeric gate parameters. Circuits declaring `parameters.symbolic` are rejected during required-feature preflight; callers can use QCI's Circuit::bind_parameters to materialize a numeric-only circuit before execution.
