"""What a row of an eval CSV means. No imports on purpose.

The incremental runner (``gconbench.eval.incremental``, which loads torch and must not
import pandas) WRITES the rows; the population guard (``gconbench.eval.population``,
pandas only) READS them. Both take the one definition from here, so writer and readers
cannot drift apart.

A row is ``pair_id, metric, value, skipped, reason, ...``:

- a VALUE: ``skipped`` False;
- a DELIBERATE SKIP: ``skipped`` True with the metric's own reason. The metric declared
  the pair out of its scope. It is an answer;
- an EXCEPTION ROW: ``skipped`` True with a reason that starts with ``ERROR_PREFIX``. The
  metric raised; the pair was not scored. It is no answer: the runner tries the cell
  again on the next run, and readers treat the pair as unscored.
"""

ERROR_PREFIX = "error:"
