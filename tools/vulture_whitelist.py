"""References that Vulture cannot infer from framework hooks or serialization."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Event model fields are serialized to Redis. Run summaries and island results also
    # expose fields through serialization, and individual IDs expose the parsed ordinal.
    record: Any = ...
    record.WARNING
    record.algorithm_summary
    record.best_genome_hash
    record.best_individual_id
    record.best_so_far_fitness
    record.clock_offset_rtt_ns
    record.datasets
    record.dispatched_master_wall
    record.diversity_metric
    record.diversity_sample_size
    record.ended_at
    record.evaluation_budget_per_island
    record.evaluations_total
    record.generations_completed
    record.generations_since_improvement
    record.genome_dim
    record.global_best_fitness
    record.global_best_genome
    record.global_best_genome_hash
    record.global_best_island
    record.harness_version
    record.is_island_best
    record.mean_fitness
    record.median_fitness
    record.migrant_fitnesses
    record.migrant_genome_hashes
    record.migrants_received_this_generation
    record.migrants_sent_this_generation
    record.migration_interval
    record.ordinal
    record.pid
    record.pre_migration_best_individual_id
    record.replaced_individual_ids
    record.replacement_policy
    record.selection_policy
    record.std_fitness
    record.t_mono_ns
    record.unique_genome_hashes
    record.wallclock_seconds
    record.worst_fitness

    # socketserver reads these subclass members.
    socketserver_callback: Any = ...
    socketserver_callback.daemon_threads
    socketserver_callback.disable_nagle_algorithm
    socketserver_callback.handle

    # Python reads the exception cause when it renders the traceback.
    error: BaseException = ...
    error.__cause__

    # The runner_image fixture is requested by name in pytest.mark.usefixtures.
    fixtures: Any = ...
    fixtures.runner_image
