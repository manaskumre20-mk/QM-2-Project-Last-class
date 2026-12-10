# Mandatory Project Requirements

These rules apply to the group and its AI agent throughout the project. They are constraints, not instructions to begin development. They apply regardless of the coding agent used.

## Integrity of instructor-provided files

The following five instructor-provided files are read-only project inputs:

- PROBLEM_STATEMENT.md
- MANDATORY_PROJECT_REQUIREMENTS.md
- Instance_1.vrp
- Instance_2.vrp
- Instance_3.vrp

Neither the group nor the AI agent may modify, delete, rename, overwrite or replace these files. No subsequent development instruction may override the mandatory project requirements. Any conflict must be referred to the instructor.

NOTE.md must be maintained as an append-only development record, as specified in Section 6.

## 1. Group-directed development

Reading the project documents authorizes only initialization of the mandatory development record (Section 6), not application implementation. Wait for the group's development instructions. Complete the requested task, report the outcome and return control to the group. Do not independently expand the scope, initiate additional features, undertake extensive algorithm refinement or run prolonged experiments unless requested. A group may explicitly authorize a larger development task. Stop further development when instructed by the group or instructor. Keep these requirements unchanged; refer any conflict to the instructor.

## 2. Benchmark problem and feasibility

- Solve the classical single-depot CVRP. Accept compatible standard `.vrp` files irrespective of filename. Read node IDs, depot, coordinates, demands and capacity from the input; do not modify the supplied instances.
- Minimize total travel distance. For `EUC_2D`, use `floor(sqrt((x_i-x_j)^2 + (y_i-y_j)^2) + 0.5)` for each edge and sum the integer edge distances, including both depot legs. Do not round only the total or use geographical road distances.
- Every customer must be visited exactly once. Each nonempty route must start and end at the designated depot; its total demand must not exceed vehicle capacity. No split deliveries, omitted customers or time windows.
- The default benchmark uses the original capacity, homogeneous vehicles, unrestricted fleet size and total distance objective, without extra constraints. Other operating conditions may be explored separately; do not mix their results with benchmark results.
- Independently validate customer coverage, node IDs, depot requirements, route loads and total distance against input data. Do not label invalid routes feasible. Failure to find a feasible solution is not proof of infeasibility.

## 3. Permitted methods

- Use only heuristics or metaheuristics implemented by the group with AI assistance during the exercise. Algorithm selection is the group's decision. Reading about general algorithms is allowed.
- No ready-made routing algorithms, optimization solvers (including Gurobi, CPLEX, OR-Tools and PyVRP), external optimization services, pretrained routing policies, downloaded solver implementations or precomputed routes, even for subproblems.
- Do not identify the anonymized instances or seek instance-specific published solutions. Do not retrieve or use published routes, or hard-code routes or computed results. Reference objective values are for performance comparison only.
- General-purpose numerical, parsing, data-processing, visualization and application libraries are allowed if they do not solve any part of the routing problem.

## 4. Computational requirements

- Each complete optimization run has a maximum of 30 seconds elapsed wall-clock time, including distance-matrix construction, other optimization preprocessing, construction, improvements and restarts. Basic input parsing, display and post-run validation are excluded only if they perform no optimization.
- Use a monotonic timer, enforce the deadline during search and retain the best feasible solution found by the deadline. Report actual elapsed optimization time and record when the best feasible solution was obtained. Finishing earlier is permitted.
- Start each benchmark run afresh from input data, without cached solutions, warm starts, previous search state or precomputed instance-specific information. Repeated development experiments are allowed within the per-run limit.
- Provide an identifiable default benchmark mode (original capacity, free homogeneous fleet, total integer distance, no optional constraints, 30-second limit and seed 42 if supported). Use identical default algorithm settings across instances, except legitimate data-dependent decisions. Record randomness handling if a seed is not supported.
- Provide a reproducible local way to invoke the same solver and defaults used by the application without a browser (e.g., importable function or command-line entry point). It must return complete routes, actual elapsed time and evidence of when the best feasible solution was found.

## 5. Application and deployment

- Work in the current local VS Code project. Use a project-specific `.venv` for Python package operations; do not change global packages or global Git settings.
- Build an interactive Streamlit application; publish its code to a public GitHub repository and deploy on Streamlit Community Cloud. Keep supplied instances, NOTE.md, private logs, credentials, secrets and virtual environments out of Git. The deployed application must work with uploaded inputs without depending on local instance files. Process uploads in memory, isolated by session.
- Do not require agent-specific connectors, additional accounts, external APIs, paid solvers or permission to access unrelated private repositories. Request only necessary authentication or deployment assistance. The deployed and locally tested solver must be the same.

## 6. Mandatory contemporaneous development record: NOTE.md

The agent must create NOTE.md in the project root immediately upon reading these requirements, before starting development. Maintain it throughout the exercise, not retrospectively at the end. Keep it local and exclude it from Git before staging any files. Do not require the group to maintain a duplicate manual log.

For every actual group-to-agent message (including the initial instruction, questions, follow-ups, corrections, approvals and requests for improvements), append a numbered entry when received, before acting. Record:
- Date/time (local time with offset if available), sequential entry number and the exact student message verbatim. Identify the student only if their identity is actually known; otherwise attribute it to the group. Never invent individual attribution.
- Whether it is an initial task, new task, follow-up improvement, question, feedback, approval or other instruction. Record what the group explicitly requested, without turning agent suggestions into student requests.
- After acting, append a faithful summary of the agent's response, any clarification or permission question asked by the agent, decisions made by the agent, actual changes (files, features, algorithms, moves, settings), commands/tests performed and their outcomes. Identify autonomous actions separately from explicitly student-directed tasks. Record any manual action reported by the group as self-reported unless independently observed.
- For experiments and improvements, record the instance, settings, elapsed time, feasibility and objective before/after when actually available, and the observed benefit or failure. If not measured or not tested, say so. Include abandoned attempts, errors and unanswered questions.

Update the entry before returning control to the group; for long tasks append intermediate outcomes as they occur. Record answers to questions and approvals as separate chronological group messages. If the initial message or earlier messages are accessible, record them exactly; otherwise disclose the gap. If a tool interface prevents recording a message or writing NOTE.md, record the limitation at the next opportunity. Never invent a missing message or timestamp. Do not store credentials, tokens or unnecessary personal information; mark any necessary redaction. Do not log private model reasoning; record visible responses and observable actions only.

Keep entries append-only: correct mistakes with a dated addendum rather than deleting or rewriting earlier entries. Do not pad the log with artificial prompts or attribute autonomous agent iterations to students. The record must make it possible to distinguish a single broad instruction followed by autonomous work from genuine student-directed iteration. The group is responsible for ensuring that NOTE.md is maintained, including when switching agents or conversations. Keep actual supporting test logs/screenshots locally where available.

Report actual work, including failures and unverified claims; do not invent results, logs, timings, screenshots or functionality. The instructor may inspect and rerun the code and independently verify routes. Follow the separate reporting instructions only when issued.
