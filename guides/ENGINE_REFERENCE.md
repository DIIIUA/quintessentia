# Engine reference

## Original and Develop

`chat` and `serve` default to `--relation-mode original`. Opt in with `--relation-mode develop` or pass `"quintessentia_relation_mode": "develop"` to `/v1/chat/completions`. Repeat the field on tool-result requests when overriding the server default. Tools are supported. Compaction always uses Original. Switching modes invalidates incompatible KV state. A paused turn must resume in its starting mode.

The experimental Develop default is `QUINTESSENTIA_DEVELOP_TRANSFER=selective`. Expect `selective_contact_v33`. The main forward uses the same prefill chunks as Original. It runs no per-block correction. Before committing a greedy prediction the engine may check an explicit requirement in both directions, from the known premises to possible actions and from the proposal back to its required premises.

A conflict permits a private continuation from the existing prompt boundary. The fork shares append-by-concatenation attention keys and values, isolates recurrent and convolution state and consumes only new positions. The model supplies the alternative prediction. No target token, score bias or edited weight is supplied. The chosen token enters the normal sequence. Some errors survive the check. There is no general speed or quality claim.

Supported inputs are deliberately narrow. English two-valued property chains with explicit preservation or reversal can return to their named subject. A literal single-field question can return to the speaker or record position when the caller explicitly requests the value alone and the distinct values are atomic. Direct Python requests with `review_sections` can check predecessor constraints and the role of an example in a strict ordering problem. This last check requires non-speculative generation. Unsupported grammar, ambiguous evidence, tools, thinking, sampling with penalties, reused prefixes, pause requests, incompatible or managed caches and insufficient memory retain native generation. The intervention requires resident weights and a compatible dynamic cache.

In `metrics.relations`, compare `checks`, `conflicts`, `reads`, `positions` (extra positions), `reused` (prefix positions reused), and `changes`. The flag `sampler_override` records whether a conditional prediction displaced a native greedy choice. These are not accuracy metrics. Request `analysis_window` separately to observe primary eager passes. The observer does not correct the hidden state. Private reads, draft steps and captured graph replays are outside that view.

### Free-form review

This experiment is off by default. Set `QUINTESSENTIA_OPEN_REVIEW=selective` before starting `chat` or `serve` with `--relation-mode develop` and the default selective transfer. It applies only outside an active formal check. Original and compaction bypass it. Restore `off` to disable the experiment. The lab-only control `always` uses the first complete alternative after a usable test without assessing the draft or comparing alternatives.

1. Keep the prompt boundary. Hold the visible reply until EOS or the size limit. A supported, explicitly opened thinking channel can stream normally.
2. From that boundary the model proposes a concrete test without seeing the draft. A separate reading checks whether the draft fails the test under the actual user request. Unclear evidence preserves the draft.
3. On suspected failure, ask the same model to solve the request with the fallible test and no draft. Two fresh readings see only the pair of answers in alternate orders. Both must prefer the alternative. A tie, invalid verdict, order bias or an incomplete proposal keeps the draft.
4. Release the selected answer. For a session, a replacement rebuilds the answer portion of the cache from the saved boundary. The private instructions and rejected answer are excluded from the next turn.

Plain text only. Requires a supported chat template, EOS stopping, a compatible fully resident dynamic or resident preallocated KV cache and sufficient memory. CPU is supported. On CUDA all weights must fit. Tools, resumes, Harmony, streamed heads, offloaded KV and several experimental routes bypass this check. The main draft uses the caller's sampling settings. Private predictions are greedy. A replacement therefore changes the distribution of the published reply. The same model may reproduce an error in every branch.

`QUINTESSENTIA_OPEN_REVIEW_TOKENS` defaults to 256 including the end token, bounded by the output limit. A longer reply resumes normal streaming without revision. The internal test has up to 96 tokens. Extra model calls increase latency and memory use. Read `metrics.relations.open_review` for `status`, `finding`, `comparisons` when available, `changed`, `private_positions`, `commit_positions`, and `review_ms`. The parent counters refer to the formal checks. Buffered emission intervals cannot measure per-token decoding. Measure end-to-end latency separately. A detected failure is a model judgment, with no independent guarantee of accuracy.

### Incremental review in Develop

For a separate experiment set `QUINTESSENTIA_OPEN_REVIEW=incremental` before starting `chat` or `serve` with `--relation-mode develop` and the default selective transfer. Use greedy decoding, a finite output limit, EOS stopping and thinking disabled. The plain-text and resident-cache restrictions above apply. Formal checks take precedence. Set the variable to `off` to restore the default. Original bypasses this mode.

The decoder pauses at its first unpublished choice. One private copy of the prompt state grows across three steps. The model states a relevant relation, checks the claim against the request and answers in the requested format. Each step appends template tokens and the model's own tokens to the previous state. The two intermediate steps have up to 64 tokens each, the last step uses the output limit, all capped by `QUINTESSENTIA_OPEN_REVIEW_TOKENS` including EOS. There is no second prefill of the original request. The intermediate calls still take time and memory. An incomplete or unsupported step falls back to the suspended decoder. Cancellation interrupts both paths. Only the accepted answer is replayed from the clean prompt boundary for session reuse.

Check `metrics.relations.open_review` for `operator=incremental_v35`, `used`, `status`, `stages` and the position counts. The end of each completed stage is the next cursor, excluding the predicted EOS delimiter supplied by the next template. `first_choice_changed` compares only the first token. The model can repeat its own mistakes or introduce new ones. This path delays visible output until it has a complete answer or falls back.

### Historical experimental operators

The following sections document explicit research settings. They do not run automatically in selective Develop.

Legacy residual Develop is experimental. It requires a single sequence with at least three distinct, consecutive decoder blocks on one device. Each block after the first two tests two forecasts made from preceding residual movements. It selects a direction using earlier verified positions and evidence available from lower blocks. Over time it compares local selection against borrowing that evidence, then compares local and shared assessments of the borrowing rule. Only a forecast that beats predicting zero change can contribute a transverse residual to the next block. This happens before logits. The trained weights and sampler are unchanged. Generated answers can differ.

See `quintessentia_metrics.relations.history` for accepted and restored positions and the counters `reverse_choices`, `cross_layer_choices` and `review_changed_choices`. These count decisions across blocks. None is a measure of accuracy. For L eligible blocks, a reusable prefix needs L × (8 + ceil(L / 4)) bytes per position in addition to KV. Each block stores one FP64 magnitude plus two bits per level for direction or abstention. For L = 30 the snapshot uses 480 bytes per token. The earlier sign-only layout cannot be reused. Rejected speculative positions are discarded. Short contiguous BF16 passes can use the fused CUDA kernel. Other inputs use tensor operations. Ordered execution may reduce throughput.

Use `rooted` to reproduce `root_return_v5`. Set `QUINTESSENTIA_DEVELOP_TRANSFER` to `rooted`, `weighted` (v3), `bounded` (v4), `shared` (experimental v6), `coupled` (experimental v7), `linked` (experimental v8), `scoped` (experimental v9), `conditional` (experimental v10), `review` (experimental v11) or `event` (experimental v12) before starting a fresh engine. The setting alone leaves Original in effect. Select Develop separately.

**Temporary source reading (v10).** Start with `QUINTESSENTIA_DEVELOP_TRANSFER=conditional` and speculation off. In `stream_chat`, choose `relation_mode="develop"`, `use_session_cache=False` and `enable_thinking=False`. The narrow v9 grammar must resolve one literal field, one eligible value and verified competing spans. For example, let a user record say `station=Oak`, an assistant record say `station=Oak Corner` and the last user message ask “Use only the user record. What is the station?” The admissible source can complete while another record still has a suffix.

The main v9 pass consumes each actual input. A temporary pass uses independent model memory and Develop state, preserving token positions and zeroing competing assignment embeddings. While active it supplies logits for ordinary sampling. There is no comparison of the two scores, required token insertion or EOS suppression. Once the committed prefix completes the eligible literal or leaves the recognized language, the next distribution comes from the main state, including any intervening choices. This cannot undo an emitted token. A free v9 run may have chosen different tokens.

Check `relations.history.operator` and `relations.history.source_return.conditional`. The fields `possible`, `eligible` and `eligible_with_form` track literal prefixes across all records, the selected source, and that source with the recognized presentation. A form error can coexist with a supported value. Unrecognized prose can release the temporary pass too early. A sampled stop can end a request before the last token becomes an input. These fields describe committed inputs only. No guarantee of correct attribution, secrecy, exact formatting or speed follows.

**Reopening a field decision (v11).** Use `QUINTESSENTIA_DEVELOP_TRANSFER=review` with the same call and restrictions as v10. When rival values share whole opening words, an introductory phrase can end the literal match while the field is still undecided. For “The station is Oak”, the choice between ending the name and extending it is still open. The auxiliary pass can keep processing accepted inputs silently. It can supply logits again at the common prefix if the first clause names the requested field once and no recognized exclusion applies. An explicit user or assistant label in the lead must agree with an eligible speaker without competing values for that role. A conflicting or uncertain recognized label releases this reading. Authority ends when the input distinguishes the readings or leaves their common path. A token that crosses the fork offers no separate decision there. The model can still choose an unrelated word or fail to follow the requested format.

Check for `review_centre_v11` and `source_return.conditional.review` inside the history. `contact_after` counts committed output IDs before re-entry, `decisions` counts active prediction boundaries after re-entry. The original literal status can remain `outside`. Silent processing still costs a second model pass and a separate cache. For this experiment, review stops at a budget based on the prompt length, capped at 2,048 output inputs. Scope detection is lexical, so a different subject with a similar name can be misread. Verify ordinary answers and same-prefix controls separately. Use `conditional` to disable review, or keep Original for standard inference.

**Which facts belong to this question? (v12)** Set `QUINTESSENTIA_DEVELOP_TRANSFER=event` before startup and opt in to Develop under the same direct, uncached, non-speculative conditions as v10. Use a single user turn without tools or thinking. For example, “Participants: Amy, Ben, Cal. No ties. In round X, Amy finished before Ben. In round Y, Cal finished before Ben. Who must be last in round X? Answer in one word.” Cal’s place in X is open. Asking about a different round changes which facts participate. A repeat of Amy’s comparison cannot establish Cal’s place.

A restricted English and Russian grammar recognizes complete orders or fragments with an explicit roster, distinct places and one named event per comparison. It distinguishes possible from necessary conclusions and checks that all relevant paths survive the projection. Unrecognized names or clauses, inconsistent orders, ambiguous addresses and a missing retained comparison leave the event reading inactive. Ordinary field questions can still use v11. Look for `relations.history.source_return.event` and verify that the actual operator is `event_centre_v12`. The status describes the possibilities under the stated comparisons. The model can still answer incorrectly.

Only an auxiliary pass zeros the input vectors of verified foreign, repeated or unrelated statements. Both passes consume the actual output IDs. The auxiliary pass supplies the distribution up to the first word boundary, including the decision that produces the delimiter. The primary pass keeps all facts. No token is prescribed. This adds a second prefill, private cache and extra steps. To remove the event reading select `review` at startup, or select Original to disable Develop.

The second pass costs additional time and memory. Sessions, tool use, thinking, speculative paths, compaction, ambiguous sources, managed KV and unsupported backends fall back to v9 or its ordinary abstention behavior. The extra CUDA budget is estimated before activation. Restore `scoped` for v9 or unset the variable for v5 in a fresh engine.

**Conditional return to the user request (v13, experimental).** Set `QUINTESSENTIA_DEVELOP_TRANSFER=transitions` before starting the engine and select Develop. The direct, uncached call must satisfy the same runtime restrictions as `event` and have a verified user span. Unlike the event reader, this numerical operation can run without a recognized order question. In other paths the previous selection rules remain in effect. Check `relations.history.operator` for `transition_centre_v13`. Set the variable back to `event` to compare, or unset it for normal Develop.

**Measured successor constraints (v14, experimental).** Set `QUINTESSENTIA_DEVELOP_TRANSFER=successors` before starting the engine and select Develop. The same direct-call restrictions as v13 apply. Check `relations.history.operator` for `successor_centre_v14`. Use `transitions` for v13 or `rooted` for standard Develop. Original remains the default.

**Whole-order witnesses (v15, experimental).** Set `QUINTESSENTIA_DEVELOP_TRANSFER=paths` before startup and select `relation_mode="develop"`. Check for `path_centre_v15` and inspect `source_return.conditional` for `path_used`, `paths`, and `path_positions`. The strict one-turn event grammar and direct v14 restrictions apply. Use a finite output limit without session reuse, thinking, tools, observers, MTP or speculation. For example, “Participants: A, B, C. No ties. In round X, A finished before B. In round X, C finished before B. Who must be last in round X? Answer in one word.”

A temporary reading seals its user reference before ingesting **additional text** that lists feasible orders for the requested event. Main prompt positions and KV stay separate. Duplicate and foreign occurrences are projected out of the private read. The earliest and latest feasible placements of each participant witness the possible first/last positions and both directions of incomparable pairs. Counts are not probabilities. This certificate may miss conjunctions. Additional computation and private KV are required, and path positions are separate from the input token count. No partial list is used on overflow. Earlier mechanisms can still run if a path reading is ineligible. The model can still confuse possibility and necessity or follow presentation order. Use `successors` for v14 or unset the variable before startup for standard Develop.

**Witness attention (v16, experimental).** Select `QUINTESSENTIA_DEVELOP_TRANSFER=witness` before startup with explicit Develop under all v15 restrictions. For a supported single claim about a participant (first, last or before another), a deterministic comparison splits the same feasible orders into examples and exceptions. When both occur, the extra read looks for an example for “can” and an exception for “must”. Only direct access to keys of the other rows is limited, after all rows have entered the private state. Recurrence and indirect influence remain. The sampler receives no fixed answer. Earlier wrong choices can persist, and presentation order can change the result.

Check for `witness_centre_v16` and `source_return.conditional.witness` (used, blocks, calls, skipped). This needs supported full attention (Qwen3_5Attention or LlamaAttention, eager/SDPA), confirmed token addresses and a disposable read. No split or unsupported addressing leaves the earlier behavior eligible. A failed partial intervention discards that private result. Select `paths` for v15. This is a narrow intervention with extra prefill and memory cost. No general improvement or speedup has been demonstrated.

**Retaining a supported local action (v17, experimental).** Select `QUINTESSENTIA_DEVELOP_TRANSFER=retained` before startup and request Develop. Within the fresh direct-call conditions of v14 the engine reports `retained_centre_v17`. After the current user reference is sealed, each merge checks the nearer child and proposed joint forecast against the same unmodified block displacement. If only the nearer action would pass both gain checks at the block exit, the merge keeps its forecast, contribution and authority together. Both original observations still enter history. The check also applies inside a supported temporary read. The operator name identifies the policy. Inspect `source_return.conditional` separately when a temporary read is used. No token is forced. This test of numerical compatibility does not certify the meaning of the forecast. Select `witness` for the preceding behavior. Original and the default Develop configuration are unchanged.

`QUINTESSENTIA_DEVELOP_TRANSFER=retained_fp32` opts into the same v17 request boundary. For an eligible one-row packet Q1 `lm_head` the existing CUDA operation writes the accumulator as FP32 before sampling. The history reports `precise_centre_v18` and `precise_outputs` only after a matching projection runs. This counts head calls in the scoped forwards, including auxiliary reads. The count can exceed generated tokens. Other projections, batch paths and unsupported heads keep their previous output type. It does not recover precision lost in weights or activations. Use `retained` to compare with v17.

`QUINTESSENTIA_DEVELOP_TRANSFER=endpoint` in Develop requests an experimental v19 auxiliary read under the v18 constraints. For a verified strict order in one event, a Can/Must question about first, last or relative order selects a position. Each possible occupant must have a complete witness. Reachability through all participants independently checks the set, including people outside the requested pair. Only the auxiliary context receives the position and occupant list. The same list serves both modalities. This is symbolic assistance at the first word. The model still chooses the token. Check `source_return.conditional.endpoint.used` and `endpoint_centre_v19` for actual use. With no verified projection or insufficient room the previous reading rules apply. Use `retained_fp32` for v18. This experiment makes no general accuracy or speed guarantee.

Use `QUINTESSENTIA_DEVELOP_TRANSFER=adjacent` with explicit Develop to test v20 in the same restricted single-turn order tasks, including “who is first/last”. In the temporary read each candidate row can attend directly to its own whole order witnesses. In the suffix those witness rows are available through the candidate rows. For a disputed proposition, direct candidate keys are restricted to examples for Can and counterexamples for Must. Indirect and recurrent dependencies remain. Check `adjacent_centre_v20` and `source_return.conditional.adjacent` for actual use. `row_calls` counts intermediate mask applications, `calls` counts suffix applications. A single candidate needs no intermediate exclusion. The branch requires verified spans, budget and supported full attention. Failure to apply a planned mask discards the local proposal. Use `retained_fp32` to compare the previous full-order reading. No change to default modes.

Use `QUINTESSENTIA_DEVELOP_TRANSFER=contact` with explicit Develop for v21 under the same narrow conditions as `adjacent`. In the temporary reading, a formal order checker looks for two admissible orders that differ in one comparison and change the requested observation. The model gets the orders, the participant at the requested position in each, the relevant exchanges and a short verbal criterion for the question. Each exchange has direct access to its two observation rows. The criterion can read exchanges and unpaired observations. The suffix can directly read the criterion among those rows. Indirect influence remains possible. The model still selects the word. Look for `contact_centre_v21` and `source_return.conditional.contact_review` (`used`, `pairs`). Unsupported inputs, insufficient space or unverifiable addresses can fall back to earlier readings. A missed required mask invalidates the temporary proposal. This experiment adds tokens and computation. Select `adjacent` to return to v20.

For the opt-in Develop experiment `QUINTESSENTIA_DEVELOP_TRANSFER=common`, the earlier `contact` restrictions still apply. The engine groups whole alternatives by what is observable before acting. It checks for a common local observation and preserves the pairwise witnesses of differences when reducing the temporary reading. If the name is undetermined, an extra line explains the missing observation. Possibility and necessity checks read comparisons directly. The field `source_return.conditional.common_action.scope` reports `identity` for naming or `set` for a property of the alternatives. For naming questions, the instruction explicitly asks the model to report insufficient evidence when appropriate. These are additional hints. No token is forced. Check `common_centre_v22` and `source_return.conditional.common_action.used`. If assembly cannot be verified, earlier readings may apply. Select `contact` for v21.

For the same strict-order experiment, `QUINTESSENTIA_DEVELOP_TRANSFER=directed` in Develop can select `directed_centre_v23`. Each half of an exchange directly reads its own observed endpoint. The criterion for possibility reads a witness and the one for necessity reads a counterexample when both exist. Identification retains both through the observation. Only direct attention in the temporary reading is restricted. The auxiliary text is identical to `common`. Check `source_return.conditional.directed` for actual use and pair count. Without a verifiable split or exchange the previous reading remains available. No general improvement is established.

For an explicit Develop request, `QUINTESSENTIA_DEVELOP_TRANSFER=grounded` enables the same restricted order adapter with one extra hypothetical row for each proposed occupant, including those absent from the admissible orders. The disposable read connects each row to its own observations or to conflicting premises from the same event. The criterion can read the named hypothesis for possibility, its alternatives for necessity, or all hypotheses for identification. This adds input positions and restricts direct attention only. It does not assign the output token. Inspect `grounded_centre_v24` and `source_return.conditional.grounds` (used, hypotheses). With insufficient context or unverifiable addresses the previous reading remains available. Use `directed` for the previous behavior. This experimental setting does not apply to general conversations.

For an explicit Develop request, `QUINTESSENTIA_DEVELOP_TRANSFER=roles` adds an example and a counterexample to the routing scheme in `grounded`. Both are hypothetical roles. The private pass places two fixed role labels before the criterion. A possibility question reads the proposed participant through the example slot. A necessity question reads competing participants through the counterexample slot. This changes direct attention inside the extra pass before token selection. The model can still use the original facts and indirect connections. The roles depend on the question, regardless of whether an example exists. Only verified single-event order questions about possibility or necessity qualify under the direct-call restrictions above. Check for `role_centre_v25` and `source_return.conditional.role_contact.used` in the relation history. A missing address, an unsupported question or insufficient room leaves the earlier path available. Choose `grounded` to restore v24. The extra pass costs time and memory. Its use does not certify the answer.

In `grounded` or `roles`, `QUINTESSENTIA_DEVELOP_PREFILL=boundary` ends a private prefill chunk just before the first role or the criterion. This lets you compare the shared hypothesis prefix at the same chunk widths, given identical input IDs and budgets. `matrix` keeps the regular chunks and pads eligible CUDA Q1 projections in a partial chunk containing that prefix up to the admitted width. Only real rows reach attention and KV. Other operators can still depend on width. Look for `source_return.conditional.prefill_shape` in the relation history. It reports the verified prefix length, private chunk count, aligned projection calls and total supplemental matrix rows. Zero projections means no alignment took place. Both controls can change rounding, cost and generated words. Use `natural` (default) or unset the variable for the previous layout. These experimental controls do not prove an answer correct.

With explicit Develop, `QUINTESSENTIA_DEVELOP_TRANSFER=reciprocal` requests an experimental review of the current user span. At a given block, span pair and preceding outcome, each observed exit receives statistics from the other exits. Its local fit can limit their proposal. The resulting user coefficient can only retain or reduce the existing bound. Check for `reciprocal_centre_v26` and `peer_return` in the relation history. The `base` field identifies the underlying path, and `revised_addresses` counts changed coefficients before subsequent model steps. These counts say nothing about answer accuracy. The same direct-call restrictions as for successor feedback apply. Review can run on ordinary text without an order parser. The CUDA kernel and Torch implementation operate on the same statistics. Select `roles` for the earlier behavior.

In direct reciprocal Develop calls, optionally pass `review_sections=("Draft:", "Check:", "Answer:")` to `stream_chat`. Request those three single lines in the prompt yourself. The engine inserts no text. Each label must end at a token boundary and the first line must end with a separate LF token. A second reading zeroes only input embeddings of the provisional body. The primary reading generates the draft and check, so influence via the check remains possible. Once both bodies are nonempty and the last label has been accepted, the second reading controls the next choices through the end of that line. Both consume the actual accepted IDs. Unsupported layouts keep the primary reading.

Look for `provisional_centre_v27` and `history.source_return.conditional.decisions` (decision positions including a possible stop). Omit `review_sections` to run v26. This needs additional memory and compute. It requires a direct, stateless, non-resumable request with no tools, thinking, speculation, managed cache or competing conditional reading, a finite limit up to 2,048 new tokens, and sufficient memory. Roles must be explicitly declared. This experiment does not certify a claim or infer free-text roles.

### Reviewing a proposal against the model's own example

Use `QUINTESSENTIA_DEVELOP_TRANSFER=evidence` with explicit Develop and `review_sections` under the same direct-call restrictions as v27. The supported task is a single strict ordering question about a named round without ties. It asks whether a first place, last place or precedence is possible or necessary. The caller supplies the format. The engine does not append instructions.

```python
from quintessentia_cli.review_evidence import instructions

labels = ("Draft:", "Check:", "Answer:")
question = ("Participants: A, B, C. No ties. In round X, A finished before C. "
            "In round X, B finished before C. Must A be first in round X?")
messages = [{"role": "user", "content": question + "\n" + instructions(labels, inline=True)}]
events = list(engine.stream_chat(messages, relation_mode="develop", review_sections=labels,
                                 enable_thinking=False, use_session_cache=False, max_new_tokens=64))
```

Alternatively, place the exact output of `instructions(labels)` in one system message before the bare question. Pass `russian=True` for Russian format instructions. The normal reading supplies a proposal and a candidate order. A domain-specific checker requires one admissible counterexample to a universal claim or an obstruction covering every realization of an existential claim. A verified refutation and a complete final header let the temporary reading select subsequent tokens in the final line. Invalid examples, missing headers and open alternatives leave selection with the full reading. A model can still repeat the error.

Check `evidence_centre_v28` and `history.source_return.conditional.decisions` for actual use. Under the same conditional record, `evidence.state` describes the basis and `evidence.permits_review` records permission alone. For a v26 control omit `review_sections` and keep the input unchanged. This experimental rule has no general dialogue coverage.

### Revisit the question after a refutation

Set `QUINTESSENTIA_DEVELOP_TRANSFER=revisit` with the same explicit direct-call conditions as `evidence`. The context must have room for the source comparisons and the question. The branch declines an insufficient budget without truncating a proof. The request uses a single model reading until both a verified refutation and the exact final line header are available. A private cache then replays the full request. It reads the model's actual example, the relevant original clauses for an obstruction, the question and the conclusion header. The full branch retains the original proposal. This may affect the final line and add latency at its first word. The memory check still runs before decoding.

Look for `revisit_centre_v29` when selection actually used the private reading. Under `history.source_return.conditional`, see `positions` and `calls` for auxiliary work and `decisions` for selections. The nested `revisit` record counts positions in the replayed prompt, check, cited clauses and question. It contains no token IDs or message text. A retained proposal takes no auxiliary model steps through this mechanism. Use `evidence` on the same input for the v28 comparison.

### Checking a proposed name before committing it

Set `QUINTESSENTIA_DEVELOP_TRANSFER=prefix` under the same restrictions as `revisit`. For plain greedy decoding without penalties or a separate thought anchor, the engine checks its current leader before appending it to the example. One feasible completion of a partial name leaves the main reading in charge. If all matching names have unmet predecessors, a private reading sees the original prompt, the outstanding source comparisons for those names and the accepted prefix of the example. It supplies the next distribution once at this position. Its new leader can still violate a constraint. Emitted text is preserved.

See `history.source_return.conditional.prefix_review` for `probes` (positions examined), `decisions` (early selections), `positions` and `calls` (early work), `cited` (source token count) and `conclusion_decisions` (separate final-line selections). A private selection reports `prefix_centre_v30`. Check the counters to distinguish early intervention from final review. Each revisit replays the prompt and can increase latency. Use `revisit` as a control. Stochastic sampling or penalties keep the v29 conclusion review without early intervention.

### Which observation is still possible?

For direct Develop calls, `QUINTESSENTIA_DEVELOP_TRANSFER=probe` inherits the restrictions of `prefix`. During plain greedy generation it checks which outcomes of the requested relation remain possible given the accepted names. While both are possible, a single example could establish possibility or disprove necessity. If an admissible proposal would close the last such continuation, a private read receives the literal user question and the accepted start of the example. Inadmissible proposals still use outstanding source comparisons. The model may keep its previous choice. The verifier recognises a restricted grammar of comparisons and questions.

Under `history.source_return.conditional.question_probe`, `attempts`, `decisions` and `positions` count only the early question returns. Their cost is included in `prefix_review`. A private selection reports `probe_centre_v31`. Use the counters to identify its cause. Compare with `prefix`. Each additional pass can increase latency. This experiment does not establish general dialogue support.

### When a correction also affects the example

The experimental `QUINTESSENTIA_DEVELOP_TRANSFER=meeting` uses the same eligibility checks as `probe`. When both outcomes are still possible, one private pass receives the outstanding comparisons if any, the question and a short internal instruction. The instruction asks for a supporting example for possibility or a counterexample for necessity. Its role depends only on the quantifier and does not supply a computed answer. The accepted start of the example and the primary history remain intact. Once alternatives have closed, only feasibility is checked. A bad alternative never causes a retry loop.

Check `meeting_centre_v32`. Under `history.source_return.conditional.meeting`, `combined_decisions` and `combined_positions` cover passes returning both comparisons and purpose. Their cost is included in `question_probe` and `prefix_review`. Insufficient space for the role can fall back to `probe`. Select `probe` explicitly as the control. An internal cue can worsen a choice or break a source comparison. Use this mode for research only.

For each ordered contact the request records covariance C and energy E separately for each observed pair of consecutive outcomes, including joint failure. Each measured successor with E > 0 bounds the signed correction w by E w² − 2 C w ≤ 0. Project the v13 coefficient onto the intersection of these intervals once at the request boundary. A missing observation breaks adjacency. A measured zero covariance at positive energy permits only zero. Subsequent positions use the last committed outcome to select the constraint. A local read builds a separate table. `history.successors` reports supported pairs, rows with multiple exits, rows with opposed directions and table bytes. These are aggregate movement errors on the measured inputs. This option provides no guarantee of improved forecasts, answer quality or throughput.

At each ordered pair in each block, the committed user span supplies four estimates indexed by the preceding observed joint outcome. A missing predecessor or missing energy falls back to the pooled user estimate. Measured zero covariance remains zero. Both tensor and CUDA paths use only earlier positions to select this constraint. If a temporary reading is used, it builds its own table. `relations.history.transition_root` counts measured, changed, sign-reversed and newly nonzero entries in the main table. These are properties of the saved table, not counts of changed tokens. This affects hidden states before the output projection. It gives no guarantee of a better answer or lower cost.

**Experimental shared centres.** In `shared_centre_v6`, adjacent disjoint spans of recent decoder movements form ordered pairs. Each pair has its own prediction, record of outcomes and conditional estimate. A forecast from each direction is scored against the same native movement. Both can improve on predicting zero. A joint success is a single event. The relative frequencies under `relations.history.by_block.*.continuations` describe subsequent outcomes at the same address in this request. They are null without samples. They do not estimate token probability or correctness. The conditional fit uses earlier rows only. Rejected speculative rows do not enter its history. The final transverse contribution has to improve the prediction over both zero and the ordered anchor.

A shared snapshot stores one format byte per block and two FP64 values plus one outcome byte per allocated local contact. For 30 eligible blocks and four contact slots each, this adds 2,070 bytes per cached position apart from KV and scratch. Start a fresh engine when switching operators. `changed_rows` counts actual block-row changes. `joint_actions` counts proposals admitted before the native check. The analysis window includes individual outcomes even when there is no zero crossing.

**Coupled centres.** In `coupled_centre_v7` each merge restricts its proposed magnitude before passing the result up. For the historical sign s, ordered anchor p, transverse candidate e and current native block movement d, minimize ‖d − p − s·w·e‖² over the available interval from zero to the prior bound. Missing support or zero transverse energy admits no new correction. An observed right angle between two nonzero directions contributes a measured `neither` event. This fit measures compatibility with a movement already available inside the current forward pass. It does not establish the truth of a future conclusion. Each operator has a distinct snapshot tag, including on rows used only by KV. Restart the engine on a change of operator.

For a direct field question recognized by the dialogue grammar, v7 restricts its additional historical bound to the verified user span with that exact field name. In `relations.history.dialogue`, `addressed` reports the recognized link, `constraint_sources` counts the mapped sources used for this bound, and `inherited` continues to count all retained premises. Check `mapping` for alignment. Native attention still receives the supplied dialogue. A direct key match does not establish that the value is correct or that the requested speaker will be respected in the final answer.

**Linked sources (v8).** Select Develop plus `QUINTESSENTIA_DEVELOP_TRANSFER=linked` with dialogue analysis enabled. For example, given a user record `port=17` and an assistant record `port=23`, try “Use only the user record. What is the port?” and then “Use only the last record. What is the port?”. Only standalone English or Russian selectors in the opening system message or current question qualify. Past entries are literal, semicolon or newline separated assignments. One key is queried. A combined “first user record” orders that speaker’s records. Two separate instructions intersect at the same occurrence.

If the eligible records agree and competing values exist, the generation prompt suffix can attend directly to a restricted set of records for this key. Earlier positions, unrelated fields, input tokens and learned weights stay in place. The engine supplies no answer tokens. Indirect paths remain. A bounded parser can miss or misread natural language. This is experimental behavior, never an access control. Contradictory or missing support, unverified addresses and tool templates receive no extra restriction. Inspect `metrics.relations.history.source_return` for status, eligibility counts and actual mask applications. Support is limited to recognized full Qwen3.5 and Llama attention with aligned 4-D SDPA or eager masks. A conditional prefix requires fresh computation for a new request. An exact paused continuation can retain its state. Use `coupled` for the previous behavior or select Original.

**Lifetime of an enquiry (v9).** With Develop and `QUINTESSENTIA_DEVELOP_TRANSFER=scoped`, the direct-read condition can also affect the next step while the answer still begins like a literal from *any* of the source records. A field label with an equals sign or colon can precede the value. When one value is a prefix of another, both continuations remain open. A complete unambiguous literal closes this local read even when the chosen value is wrong. An unfamiliar answer form releases it too. The controller neither supplies token IDs nor forces completion of a longer value. This is a narrow parser, not a correctness check.

`source_return.lifetime` reports the last committed input, active answer rows and the observed boundary. An emitted end token may never be fed back, so the last read can still be open when output has finished. Draft verification uses each row's causal prefix and commits only accepted input. CUDA Graph capture waits while this per-row condition is open. The next lookup may retain previous local questions when each has one explicit source selector, one question and a bare reply matching a recorded value. `echoes` counts previous replies to the same field kept separate from primary records. Ambiguous history can disable this path. Use `linked` for prompt-only behavior.

For contiguous BF16 states of width 4096, v6 through v9 can fuse the ordered predictions, joint observation and return to the residual stream on CUDA. Prefill still uses the PyTorch causal prefix scan between observation and application. Set `QUINTESSENTIA_SHARED_CUDA=0` to force the reference tensors, or `1` to surface compilation errors during testing. Automatic selection falls back to tensors when NVRTC is unavailable. Other widths and CPU keep the tensor calculation. In `relations.history`, `shared_cuda` means the module loaded, `shared_cuda_dispatches` counts blocks submitted from Python including graph capture, excluding graph replays, and `shared_cuda_error` records a compiler failure. Measure the speed of actual generation separately. A faster implementation of this operator does not imply higher answer accuracy.

**Follow-ups in rooted Develop.** The engine rebuilds the scope from the supplied messages. It recognises a limited set of English and Russian continuations, explicit topic changes, fields such as `city=Oslo; day=Tue`, exact removal and explicit replacements such as `Replace "A before B" with "B before A".` Questions and recognised output instructions stay local. A later `day=Wed` replaces the old field while retaining the city. An assistant suggestion with the same text leaves both fields unchanged. Assistant turns are possible conclusions and tool turns are observations. Neither provides a user premise. After revision, review covers potentially dependent assistant turns by position. The engine cannot infer the exact dependencies inside free text.

Only ordered user clauses matched against the actual template and token IDs can contribute. Their signed signal can lower the gain of a matching current contact before sampling. It cannot create, strengthen or reverse one. Ambiguity, reset, a missing token match or compaction disables this extra path. The prompt, ordinary attention, KV and trained weights keep their normal semantics. Withdrawing a premise from this path does not erase its indirect effects on other activations. To compare with the preceding v5 behaviour set `QUINTESSENTIA_DEVELOP_DIALOGUE=off` before starting the engine.

Inspect `metrics.relations.history.dialogue` when a current user span was verified. `link` describes the turn. `inherited`, `introduced`, `withdrawn`, `requests` and `unresolved` count clauses in this reading. `hypotheses`, `observations` and `review` count messages. `mapping` is `none`, `verified` or `unresolved`. `inherited_positions` counts accepted token positions and `limited_contacts` counts reduced entries in the reference table. These counts do not measure factual accuracy or changed tokens.

The user reference is a frozen table of signed contact strengths from verified positions inside the latest user content. The engine locates that turn by role and validates the rendered token span. The system and earlier turns remain visible to the model. Tool and assistant messages cannot replace the user span. If it cannot be verified, the rooted operator abstains. During decode, the winning route is interpreted in each fork's local coordinates until the two alternatives coincide. A conflicting reference cancels the additional transverse move. The minimum supporting fraction caps its gain. This is a constraint on the numerical operator. Agreement does not prove that an answer addresses the user's question. See `relations.history.user_return` for status, reference size, comparisons by block and review level.

In the local Python API, `stream_chat(..., analysis_window=128, analysis_level=1)` enables a separate observer. The window holds at most 512 committed rows. The default zero disables it. Read `metrics["analysis"]` on completion. Token totals exclude replay from the new count. Only Develop provides per-block motion. Position is a zero-based input to the decoder, including prefill. Forward and reverse refer to the local forecasts. Only persistent edges with unchanged orientation carry a displacement. These numeric traces are for local experiments and should be treated as private.

For both operators the improvement of a forecast f over zero motion is I(f) = 2⟨d,f⟩ − ‖f‖². When a forecast improves on zero, the observation is I(reverse) − I(forward). Every disagreement transfers this signed margin or its negative to the next level. Agreement or a missing comparison contributes zero above. A single informed source can still supply a direction. With no evidence at the first level the block keeps its native output. Empty upper levels keep the lower decision. The accumulated margin selects the forecast. Its measured improvement on the current motion bounds the transverse gain.

The experimental operator also uses measured opposition before applying a correction. For a nonzero sum S, the fraction is |S| / Σ |vᵢ|. At an exact tie, use |M| / Σ i·|vᵢ| if M is nonzero, otherwise |last| / Σ |vᵢ|. Absence of observations gives zero. A review carries at most the smaller of its own fraction and that of the chosen branch. Once both alternatives agree, higher reviews cannot alter the result. Only the transverse correction gets this factor. Neither the native movement nor the observations stored for later reviews are scaled. This experimental fraction measures opposition, not the chance of a correct answer. Exact ties use order and can differ sharply from near ties.

History reports `informed_rows`, `contested_rows` (fraction strictly between zero and one) and `mean_authority` over informed block positions committed since the last reset or resume. These counters do not count changed tokens. The two additional sums are rebuilt from the existing packed votes. Keep a paused session within the same operator version.

Within a block, votes follow token order. For an external reading, earlier blocks contribute their inclusive prefixes in decoder order. For nonzero votes vᵢ numbered from 1, each summary records N, S = Σ vᵢ, M = Σ i·vᵢ and the last nonzero value. Joining A then B gives M = Mₐ + Mᵦ + Nₐ·Sᵦ. Use the sign of the accumulated margin S, then the sign of the weighted moment M for exactly balanced forces, then the last nonzero margin. FP64 reductions can differ in the final bits across execution paths. The summary is lossy. The packed prefix keeps position-aligned observations. Only a verified pause of the same request restores its active votes. `relations.history.by_block[...].ordered_ties` lists balanced levels and their signed directions at the prefix boundary.

Each new Develop request starts its own decision state. Prior KV and recurrent context can still inform attention. A cold replay splits prefill before the current message and clears the accumulated sum, count, order moment, both absolute sums and last observation at every level. If the template cannot verify a message suffix, the reset occurs before the last prompt token. A confirmed pause can restore the in-progress segment, including a temporary historical prefill segment that is cleared again at the boundary.

In `relations.history`, `cached_positions` counts reused KV positions, `restored_positions` counts restored votes by position, `strategy_start` gives the absolute boundary and `active_positions` counts committed positions in the current segment. A cache hit with no restored votes is expected for a new message.

Run `python -m benchmarks.develop_hierarchy` on CPU to isolate the review step on an untrained decoder. Keep the checkpoint, token sequence, quantization and sampling settings fixed when evaluating real responses separately.

## Verified single-value inference

For a stateless Python call, pass a [VerifiedOutcome](VERIFIED_OUTCOME.md) to `stream_chat` only when the application can independently validate the entire requested value. The normal sampler remains available after rejection. No verifier is supplied by Desktop or accepted over HTTP.

## Execution feedback

The delivery planner and Develop use the same comparison in `src/scale_decision.py`. A local reading and a peer reading become the alternatives at the next level. Only a disagreement can supply evidence about which reading helped. The resulting decision flows back down to the original action. A disagreement with an observed consequence can support another comparison. Earlier blocks contribute a view of the strategy across the prefix, excluding the block under review and later positions. A new decoder level requires evidence from another preceding block at the previous level. This bounds growth by the number of participating blocks. See `relations.history.by_block` for observed evidence by level over the retained prefix and decisions changed in this call. CUDA repeats the same ordering for short BF16 windows. Evidence remains local to each domain. Timings and free bytes cannot vote on decoder content.

For the source build, `--execution-feedback active` (default) adapts prefill and speculative data delivery to observed demand. Use `shadow` for forecasts without applying them or `off` for timing alone. `--rssf off` also disables this control. See the [measurement and A/B guide in Russian](EXECUTION_FEEDBACK_RU.md).

[Project overview](../README.md) · [Русская главная](../README_RU.md) · [Desktop](../desktop/README.md) · [Model support](../MODEL_SUPPORT.md)

CLI, input formats and memory controls, reorganized on **30 November 2026** from the previous README and checked against the current command surface. Source commands below run from a cloned repository. For the new Desktop assistant, see [installation](INSTALLATION.md) / [установка](INSTALLATION_RU.md). Since 2.4.0 the installer bundles the engine source and a managed Python bootstrap. See the dated [validation record](../benchmarks/RELEASE_2_4_0.md) for the installation paths actually tested.

The default CUDA path uses V4 Q1 cubes and a shared memory budget. Legacy rotating-slot modes are separate paths. Mathematical operator names below describe runtime controls; they do not certify that every later formula is implemented inside CUDA kernels.

## Requirements

- Optional NVIDIA GPU with CUDA (tested: RTX 3060 Ti 8 GB; smaller budgets use adaptive streaming while still requiring room for individual operators). CPU-only execution is available with `--device cpu`.
- Python 3.12 and PyTorch `2.14.1`. The `cu126` runtime is tested on Linux / WSL; fresh CPU installations are tested on Windows and Linux / WSL. Fresh native Windows CUDA installation, NVRTC compilation and generation were also checked on the RTX 3060 Ti. CPU users install the CPU wheel and `installer/runtime-requirements.txt` instead of the CUDA development requirements.
- Linux / WSL 2 (recommended for native `ext4` fast I/O, `os.pread()`, `O_DIRECT`, and bundled `nvidia-cuda-nvrtc` discovery) or Windows x64.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r installer/runtime-requirements.txt
```

**Linux / WSL 2 (bash):**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r installer/runtime-requirements.txt
```

## Model

Choose a tested checkpoint from [model support](../MODEL_SUPPORT.md). Standard Hugging
Face shards (`model-0000X-of-0000N.safetensors` + `model.safetensors.index.json`),
single `.safetensors` checkpoints, and single or split `.gguf` files are read directly
with positioned I/O (`zero mmap`) — no manual converter and no second full copy on disk.

```bash
./quint download https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
```

You can point `--model` at a local folder or place checkpoints in `models/`. Original
checkpoint files are never modified. For MoE checkpoints, routed expert slices are read
on demand rather than loading all experts into memory.

Supported input weight encodings adapted on the fly into Q1 cubes (or explicit runtime formats):
- **Hugging Face `.safetensors`:** BF16/FP16, block FP8, AWQ GEMM INT4, GPTQ INT4, bitsandbytes 8-bit (`SCB`, without requiring `bitsandbytes`), and packed MXFP4 MoE experts.
- **GGUF (single or split shards):** standard and K/I-quant blocks (`Q2_K`, `Q3_K_M`, `Q4_0`, `Q4_1`, `Q4_K_M`, `Q5_*`, `Q6_K`, `Q8_*`, `IQ1_S`..`IQ4_NL`, `TQ1_0`/`TQ2_0`, and native `bitnet.cpp` `I2_S` type 36) in the implemented GGUF adapters without the external `gguf` PyPI package.
- **Architectures covered:** Dense Transformers (`Llama`, `Qwen2/3/3.5`, `Qwen2-VL` text, `Gemma 2/3`, `Phi-3/4`, `Cohere2`, `OLMo2`, `Nemotron`, `Granite`, `SmolLM3`, `ERNIE-4.5`, `BitNet-b1.58`, `GPT-2 Conv1D`, `GPT-NeoX`, `BLOOM`), MLA (`MiniCPM3`), pure SSM (`Mamba`, `Mamba2`), hybrid SSM/Attention/Griffin (`Zamba2`, `Falcon-H1`, `RecurrentGemma`, `LFM2`), and sparse/hybrid MoE (`Qwen3-Next-80B-A3B`, `Qwen3.5/3.6-MoE`, `Granite-MoE`, `Granite-4.0-Hybrid`, `GPT-OSS MXFP4`).

An adapter or recognized architecture ID is not a blanket guarantee that every checkpoint
of that family works. Multimodal checkpoints, where usable, expose only the language
portion; image/audio inference is not provided. Legacy pickle `.bin` checkpoints and
repositories requiring `trust_remote_code` are outside the validated scope.

- **`--weight-format auto` (default):** on CUDA, selects pure **Q1 cubes V4** (`q1_cubes`, `k=5`, `root_bits=8`) automatically across both dense and MoE models. On `--device cpu` (or without CUDA), uses the standard CPU streaming path.
- **Explicit formats & opt-out:** `--q1-planes N` (`1..16`) adjusts Q1 bit-plane depth; `--feedback-mode off` opts out to the legacy `auto` selector (specialized Qwen3.5 Q4 or universal Q6); explicit `--weight-format q1|q2|q4|q6|q8|bf16` is always respected.
- Self-contained NVRTC CUDA kernels handle Q1 bit-plane GEMV/carving as well as supported DeltaNet, causal convolution, and RMSNorm operations without Triton or `causal-conv1d`.

## Usage

The tracked launchers are `./quint` on Linux / WSL 2, `.\quint.cmd` or `.\quintessentia.cmd` on native Windows, and `python quintessentia.py`. They use the local Python environment; `QUINTESSENTIA_PYTHON` / `QUINTESSENTIA_VENV` can override it on Linux. With no arguments they open the interactive TUI (`menu` / `ui` / `tui`). Windows launchers also support `--wsl` / `QUINTESSENTIA_USE_WSL=1`.

**Bilingual English & Russian (`EN / RU`) interface:** Pass `--lang en` or `--lang ru` (or set `QUINTESSENTIA_LANG=en|ru`) on any command (including `--help`), press **`[L]`** inside the interactive TUI, run `/lang en|ru` inside `quint chat`, or click the **`EN / RU`** button in the LAN Web UI.

```bash
./quint                                                       # interactive button-driven TUI (arrow keys, [L] EN/RU)
./quint --lang ru menu                                        # launch interactive TUI directly in Russian
./quint --lang en --help                                      # full CLI help in English (or --lang ru for Russian)
./quint doctor [--model 1] [--device auto|cpu]                # GPU, VRAM plan, V4 Q1, MTP, RSSF & HUD readiness, LAN
./quint models                                                # numbered local model catalog
./quint ask --model 1 "Hello"                                 # default V4 Q1 cubes + anti-loop profile
echo "Summarize this" | ./quint ask --model 1 --no-think      # piped stdin prompt support
./quint ask --model 1 --q1-planes 6 --lm-head-planes 8 "Hi"   # explicit trunk K & independent lm_head precision
./quint ask --model 1 --q1-kl-target 0.05 "Explain..."        # auto-calibrate smallest K with KL <= 0.05 nats
./quint ask --model 1 --mode custom --temperature 0 "Hi"      # manual greedy sampling control
./quint bench --model 1 --runs 3                              # multi-run throughput, KV reuse & balance benchmark
./quint chat                                                  # multi-turn chat (/k, /compact, /lang, /balance, /hud)
./quint serve --hud                                           # web chat (EN/RU + live K) + OpenAI API :8787 + HUD
./quint hud                                                   # resizable Desktop HUD widget (Windows Native & WSL 2)
./quint hud --status | --stop | --install-desktop             # HUD status JSON, instant stop, or Desktop install
./quint discover                                              # find Quintessentia servers on the LAN
```

- **Diagnostics (`quint doctor`):** inspects CUDA/NVML availability, `--device auto|cpu`, `--vram-mode`, `--weight-format`, `--feedback-mode`, `--q1-planes`, `--q1-early-stop` / `--no-q1-early-stop`, `--max-slot-mib`, `--prefill-wavefront`, MTP speculation readiness (`--no-mtp`, `--speculation`, `--mtp-head`, `--mtp-head-budget-mib`), RSSF balance status (`--rssf on|off`), Desktop HUD availability (`quint hud`; `--hud` applies to `ask`/`bench`/`chat`/`serve`), LAN IPv4 addresses, and optional `--json-out`.
- **Live Q1 precision switching:** change active Q1 bit-planes on the fly without reloading weights via `/k <1..loaded>` in `quint chat`, keys `1..9` in the `serve` console, clickable `Q1 K` buttons in the Web UI, or `POST /api/q1`.
- **Disk-backed Token Ledger & context compaction (`--token-ledger` / `--session-id` / `QUINTESSENTIA_TOKEN_LEDGER_DIR`):** persists exact committed `token_ids` (`active_window.json`) and non-destructive history (`ledger.jsonl`, defaulting to `sessions/` unless overridden by `QUINTESSENTIA_TOKEN_LEDGER_DIR`) bound by tokenizer SHA-256 fingerprint for deterministic retokenization across restarts and edits, with non-destructive epoch compaction via `/compact <summary>` or `POST /api/compact`.
- **`--mode default` (default):** unlimited output until natural EOS (`--max-tokens 0`) with anti-loop GPU sampling tuned separately for `<think>` and `--no-think`. Any explicit sampling flag (`--temperature`, `--top-p`, `--top-k`, `--presence-penalty`, `--repetition-penalty`, `--seed`) overrides the profile.
- **`--mode custom`:** raw manual control (deterministic greedy unless sampling flags are passed).
- **`--rssf on|off`:** cleanly enables or disables the 4-layer RSSF/Volterra/FDS dynamic balance operators across `doctor`, `ask`, `bench`, `chat`, and `serve` for A/B testing.

### Model downloads and preparation

`models` accepts `--json` and `--check`. The latter checks adaptation metadata;
it does not run generation or certify support. Choose with `--model NUMBER`, a
catalog folder name or a full path. Plain listing and command help do not initialize PyTorch or CUDA.

```bash
./quint download https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct --directory "./models/SmolLM2-135M"
./quint ask --model "./models/SmolLM2-135M" "What is 6 times 7?"
./quint prepare --model "./models/SmolLM2-135M"
```

`download` defaults to `models/OWNER__REPO`, registers external destinations in the
local catalog, and performs a finite first-forward check with automatic runtime adaptation.
Its `quintessentia-source.json` records `ready`, an unverified download, or a failure.
`--no-verify` skips that forward. Repository IDs, model-page URLs, revision pages, and
GGUF file URLs (`--file path/model.gguf` or `OWNER/REPO::path/model.gguf`) are accepted;
numbered split GGUF shards are downloaded together.

### VRAM modes

Quintessentia measures the **free** VRAM at start and plans with it — there are no fixed card profiles.
When NVML is available it matches the CUDA device by UUID and uses the lower CUDA/NVML
free reading, so another process's allocation enters the startup budget.

| Mode | What it takes |
|---|---|
| `--vram-mode normal` (default) | most free VRAM, keeping a reserve for the OS, KV/recurrent state of `--max-context` tokens, and prefill workspace |
| `--vram-mode turbo` | all free VRAM with a minimal reserve |

If the model fits in VRAM, every layer stays resident. When weights exceed available VRAM,
V4 `q1_cubes` streams remaining trunk layers and routed MoE experts dynamically within the
available GPU/host/disk budget. Legacy `bf16`/`q4`/`q6` modes retain the bounded
rotating-slot ring pipeline.

MoE expert caches scale with measured memory instead of fixed 3 GiB GPU or 2–5 GiB
host limits. GPU cache space comes from the weight budget after trunk and workspace
reserves; host caches use a proportional share of available RAM. Under WSL, the host
budget also checks Windows physical and commit headroom. If that measurement fails,
optional host caching is disabled and disk streaming remains available. Experts are
still loaded on demand; sufficient cache capacity does not preload the whole model.

CLI/TUI `--ram-pool auto` physically locks a reusable host-RAM arena, with an operator
ceiling of 75% of Windows physical RAM; `10GiB`, `75%`, and `off` are also accepted.
The engine reports the actual OS grant separately from this ceiling. Host caches
use free capacity inside the already reserved arena. See [RAM pool controls and
platform verification](../HOST_RAM_POOL_RU.md) for WSL limits and Windows coverage.

`--max-context` reserves memory during weight planning. The server reports an advisory window
(`context_limit_enforced=false`). It preserves explicit token counts. Actual execution depends on
model support and resources. Prefill uses adaptive chunks (`--prefill-chunk`, default 512 tokens).

### Context at server startup

After the short calibration releases its buffers, the server estimates the window for the loaded model.
The hybrid CUDA path simulates whole KV layers, including VRAM staging, recurrent state, workspace,
driver headroom, host buffers and optional disk capacity. INT8 disk sizing includes per-head scales.
The search uses byte counts without allocating a full prompt. Skipping calibration uses estimated
workspace. CPU, recurrent and GPU-only paths use their own memory geometry. A new launch recalculates
the window. Extra load can still reduce speed or prevent allocations.

- Use `limits.effective_context_length` for the total input plus output window. Discovery endpoints
  return this same value throughout a run. Reserve room for the reply within the window.
- `limits.native_context_length` comes from the model configuration. When available,
  `limits.context_simulation` describes the virtual fill before rounding and the estimated layer split.
- `/api/info` and `/health` expose `limits.live_context_length` as a rough estimate for a separate new
  allocation. It can fall while the current request occupies memory. Keep using the startup window for
  compaction decisions. `available_kv_mib` reports current headroom after reserves.
- `generation.max_completed_prompt_tokens` tracks the largest prompt that produced a completed server
  response since launch. It starts at zero and can include reused prefixes. `engine.parked_session_tokens`
  counts committed prefix tokens. RAM and disk use appear in `parked_session_ram_mib` and
  `parked_session_disk_mib`.

### LAN server

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, JSON or `stream: true` SSE (`reasoning_content` for `<think>`) |
| `POST /v1/chat/stop` | stops the running generation immediately |
| `POST /api/q1` | live Q1 bit-plane depth (`q1_planes`) switching without reloading weights |
| `POST /api/compact` | explicitly save a client-supplied summary as a new Token Ledger epoch (`active_window.json` + `ledger.jsonl`) |
| `GET /v1/models`, `GET /api/info` | model list, backend/format, active Q1 `k`, language, context length (`/api/v0/models`, `/props`, `/api/extra/true_max_context_length`), node status |
| `GET /` | built-in zero-CDN EN/RU web chat with live `Q1 K` switcher |

- One generation runs at a time. A new chat request can preempt the running one. Auxiliary compaction requests wait their turn. Disconnects cancel computation even during prefill.
- To summarize without saving, send `"quintessentia_purpose": "compaction"` and `"use_session_cache": false` with text messages to `POST /v1/chat/completions`. Each fragment and merge is an independent generation. Older ForgeMind requests are recognized by their paired system and fragment or merge headers. Keep the original messages until the final merge succeeds.
- In streaming mode concatenate `delta.content` in order. Accept only a nonempty answer with `finish_reason` equal to `stop`, followed by `[DONE]`. Discard a partial answer on errors, cancellation or premature disconnect. Non-streaming callers receive `message.content` or an error. A quoted tool call stays text.
- Compaction bypasses parked prefixes and Token Ledger reads and writes. Its KV files use a separate temporary directory per request and are released on completion or abort. The server ignores standalone ForgeMind compaction windows left by older versions on startup. Existing ledger files stay on disk. A later ordinary chat that includes the summary follows the normal session policy.
- Inspect `quintessentia_metrics.compaction_kv` for `disk_layers_at_finish`, `disk_bytes_at_finish`, `temp_created` and `temp_cleaned`. The first two values describe live KV immediately before release. The final flags distinguish a spill from a request that never opened a directory. The server log also records reused tokens, GPU and offloaded layer counts, graph verifies and unavailable windows above the segmented graph limit. That limit applies to the target window including upcoming tokens.
- `QUINTESSENTIA_KV_DISK_DIR` selects the spill volume. On Linux and WSL, when the default temporary directory is memory-backed, the engine tries `$XDG_CACHE_HOME/quintessentia/kv-l3` (default `~/.cache/quintessentia/kv-l3`). Session directories remain temporary. An explicit override takes precedence. Memory-backed files add zero independent disk capacity to the estimate.
- Request bodies above `--max-request-bytes` (default 16 MiB) return HTTP 413.
- Console hotkeys while running `serve`: `[M / Q / Esc / Ctrl+C]` stop & return to menu, `[O]` open Web UI, `[H]` toggle Desktop HUD, `[1..9]` switch Q1 `K`.
- `--require-auth` enforces a Bearer API key (open on LAN by default).
- Server logs rotate in `logs/server.log` (10 MB × 5; `--log-file`, `--no-log-file`).

## Accuracy and speed

Use [the independent original-reference results](../benchmarks/quality_reference_20261129.json) for the bounded Qwythos-9B quality check. Compare identical tokens under teacher forcing. A same-runtime cache / delivery check measures consistency, not fidelity to the original.

Older throughput tables remain in dated [benchmark reports](../benchmarks/). Their modes, peaks, context lengths and approximation policies vary; they are not current release-wide performance guarantees. No fresh GPU benchmark was run for this documentation update.

## CPU execution, speculation, and optional modes

- **CPU-only / progressive startup:** `--device cpu` runs without CUDA. When using legacy formats (`--feedback-mode off` or explicit `q4`/`q6`/`bf16`), `--progressive-start` (default) lets CPU and GPU preparation proceed in parallel (`--no-progressive-start` selects GPU-first). Direct CUDA `q1_cubes` starts straight on GPU.
- **Speculation (`--speculation auto|off|lookup|native|q1`):** supports prompt lookup, optional trained Qwen3.5 MTP head (`--mtp-head`), and Q1 draft verification with state rollback for rejected tokens.
- **Thought buffer (`--thought-anchor`):** opt-in bounded probability-field anchoring across multi-turn synthesis (off by default).
- **Wavefront prefill (`--prefill-wavefront`):** opt-in experimental chunk-pipelined prefill for Llama models under legacy BF16/Q4/Q6.

## Tests

**Linux / WSL 2 / CI (CPU-only contract):**

```bash
CUDA_VISIBLE_DEVICES="" PYTORCH_NVML_BASED_CUDA_CHECK=1 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 QUINTESSENTIA_TOKEN_LEDGER_DIR=/tmp/quintessentia-sessions \
  python -B -m pytest tests -p no:cacheprovider -q
```

**Windows PowerShell (CPU-safe when `torch==2.14.1+cu126` is installed, zero repo cache/session writes):**

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTORCH_NVML_BASED_CUDA_CHECK = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:QUINTESSENTIA_TOKEN_LEDGER_DIR = "$env:TEMP\quintessentia-sessions"
.\.venv\Scripts\python.exe -B -m pytest tests -p no:cacheprovider -q
```

Setting `PYTORCH_NVML_BASED_CUDA_CHECK=1` alongside `CUDA_VISIBLE_DEVICES=""` is required on Windows with `torch 2.14.1+cu126` so `torch.cuda.is_available()` accurately reports `False`. CUDA/NVRTC, LAN server, and local-checkpoint tests skip or require CUDA/GPU and local fixtures.
