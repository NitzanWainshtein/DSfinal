# AI development log

The brief (page 24) requires at least six records: two **design**, two **implementation**, two **checking/debugging**, each with task, prompt, response excerpt, decision, code/change reference and executed verification. At least two must describe a proposal that was **rejected or corrected**.

The team (Nitzan Wainshtein, Aviv Oz) developed the project with Claude (claude.ai, 8-9 Nov 2026) and Claude Code in VS Code. Each record below describes one interaction: what the assistant proposed, what the team decided and why, and how it was verified. Corrected or rejected proposals: I1, I2, C3.

---

## D1 - Design: choosing Option B and the module layout

* **Task:** choose between Project A and Project B and plan the code organisation.
* **Prompt (summary):** shared the course page and asked to start the final project.
* **Response excerpt:** compared both briefs (data, methods, screens, LLM dependency) and recommended B as "fewer moving parts, no API dependency, closer to the lecture material"; proposed `data.py` / `features.py` / `models.py` / `train_evaluate.py` / `app.py` / `checks/`.
* **Decision:** chose Option B, mainly because of resources: Project A depends on a paid LLM agent at run time and is more complicated to build and run, while Project B can be built and reproduced with standard Python libraries only.
* **Reference:** repository layout, first commit.
* **Verification:** layout matches brief page 22.

## D2 - Design: historical inputs by exact timestamp lookup

* **Task:** decide how lag features are built so that missing hours cannot leak or shift.
* **Prompt (summary):** implement the page 6 inputs with the page 4 audit rules.
* **Response excerpt:** used `clean[col].reindex(t - k hours)` (exact lookup) instead of `shift(k)`, plus a rolling 24-hour mean over the *complete* hourly calendar with `min_periods=24`.
* **Decision:** accepted. The inputs must not misrepresent the data to fit what we need: if an hour is absent, using the previous row would silently give a different hour's count (for 2011-01-02 06:00, the 04:00 count instead of the missing 05:00). Marking the input as missing and flagging it is the honest treatment.
* **Reference:** `features.py` (`build_raw_features`, `build_raw_features_fast`).
* **Verification:** `checks/test_features.py::test_missing_previous_timestamp_is_missing_not_shifted`, `test_real_missing_hour_2011_01_02_05`, `test_24h_mean_requires_complete_window`, `test_brief_worked_example_inputs` all pass (the 2012-08-01 08:00 example reproduces 487, 760, 788, 300.4167, 0.64, 0.83, 0.1343).

## I1 - Implementation: data source (correction)

* **Task:** download `hour.csv`.
* **Response excerpt:** the first attempt to download from archive.ics.uci.edu was refused by the sandbox network; the assistant fetched the file from a GitHub copy instead.
* **Correction / decision:** a mirror is not automatically trustworthy, so the file was verified before use. We did not rely on that check alone: the team downloaded `hour.csv` from the official UCI page and compared it with the repository copy. The two files are byte-for-byte identical (same SHA-256, `e03de4ee...504f`, as listed in the README; 17,379 rows, same columns and values), so the repository data is the original UCI file.
* **Reference:** `data/hour.csv`, README "Data".
* **Verification:** 17,379 rows; values quoted in the brief (2012-08-01 07:00 = 487, 08:00 = 681; 2011-01-02 05:00 absent) checked by script and by `checks/test_frozen.py::test_audit_finds_brief_missing_hour`.

## I2 - Implementation: penalty grids (correction)

* **Task:** fit Ridge, Lasso, Poisson and Bayesian candidates and select by validation MAE.
* **Response excerpt (first version):** grids Ridge {0.1 ... 1000}, Lasso {0.01 ... 30}, Poisson {1e-5 ... 0.1}, Bayesian alpha {1e-6 ... 1}.
* **Problem found:** every method selected the *smallest* value in its grid, so the optimum might lie outside the grid.
* **Correction:** grids extended downwards (Ridge to 0.001, Lasso to 0.001, Poisson to 1e-7, Bayesian alpha to 1e-8). Validation MAE then flattens (Ridge 50.228 at 0.001 and 0.01), showing a plateau rather than a missed optimum.
* **Decision:** accepted. We agreed with the assistant that a selected value at the edge of a grid means the search may be incomplete, so extending the grid was necessary. Because validation MAE stayed practically the same after the extension, we conclude that these models need very little regularisation with 11,539 training hours and 59 inputs, and that the chosen settings are not an artefact of the original grid.
* **Reference:** `train_evaluate.py` `GRIDS`; `outputs/validation_results.csv`.
* **Verification:** rerun of `train_evaluate.py`; Regularisation panel in the app.

## C1 - Checking: Poisson errors much larger than the linear models

* **Task:** explain Poisson validation MAE 84.0 vs about 50.2 for Ridge.
* **Response excerpt:** checked convergence (`n_iter_` = 236 of 5000, converged) and inspected the largest forecasts: evening peaks such as 2012-09-11 18:00 forecast 2531 against 877 recorded. With a log link, the standardised lag counts act multiplicatively, so the higher 2012 demand is extrapolated exponentially.
* **Decision:** kept the model, because the brief requires the same transformed input vector for all regression methods; documented it as a failure mode with a proposed change (log-transformed lag counts for the Poisson model, tested on validation). We reviewed the explanation and agreed: changing the inputs for one model only would break the like-for-like comparison the brief asks for, so the weakness is reported rather than hidden.
* **Reference:** `models.py::PoissonModel`; report "Limitations".
* **Verification:** saved predictions inspected; Poisson coverage 23.5% at nominal 80% recorded in `metrics.csv`.

## C2 - Checking: proving learned values do not depend on test outcomes

* **Task:** implement the page 23 check that changing test values cannot alter preprocessing, coefficients or the default.
* **Response excerpt:** refactored steps 2-4 of `train_evaluate.py` into `fit_select(clean)`, then wrote a check that reruns it on data whose test-period `cnt` and `temp` were replaced by random values and asserts identical preprocessing, coefficients, validation table and default.
* **Decision:** accepted. We agreed with the assistant's reasoning: the test scores are only an honest estimate of future performance if nothing learned (medians, scaling, coefficients, chosen penalties, default model) could have been influenced by test outcomes. Reading the code is not enough to be sure of this; the check demonstrates it by running the fit on deliberately corrupted test data.
* **Reference:** `train_evaluate.py::fit_select`; `checks/test_frozen.py`.
* **Verification:** `pytest checks` - 32 passed (see `CHECKS.md`).

## C3 - Checking: Lasso penalty selector drawn wrongly after the tab reorder (correction)

*From a later Claude Code session, 8 Nov 2026, during the dashboard redesign.*

* **Task:** check the restyled Inspect screen in a real browser. The redesign moved the Regularisation tab from first to fourth position, so it is hidden when the screen loads.
* **Prompt (summary):** no prompt was about this control. The redesign request said "Start the app, look at every screen at desktop width and at ~400px width, fix overflow"; the assistant found the problem during that check.
* **Response excerpt (translated from Hebrew):** "the penalty slider shows a wrong value after being moved to a hidden tab: the handle is at the right end with the value 0.001. I will replace it with a selectbox." More exactly, the label 0.001 was correct but the handle was drawn at the right end, although 0.001 is the first of the ten sorted options. The overflow script also flagged an `INPUT` extending past the viewport (right edge 1454 at 1440 px wide, 488 at 400 px). The hidden tab is the likely cause, but it was not isolated: the slider was not tried in a visible tab.
* **Decision:** accepted the replacement. The dropdown offers exactly the same penalty values and the same default, and we checked that it shows the correct coefficients (see Verification). Since the slider has been removed, we did not investigate the root cause further; the hidden-tab explanation remains an unconfirmed hypothesis.
* **Reference:** `app.py::tab_regularisation`, `st.select_slider` replaced by `st.selectbox("Penalty for coefficient table", ...)`, default still the selected penalty; commit `607031b`.
* **Verification:** after the change the overflow script no longer flagged the `INPUT` at either width, and the 400 px screenshot shows the selector at 0.001. A one-off Streamlit `AppTest` run (not part of `checks/`) showed intercept 148.033 at the default and 151.166 after selecting penalty 1.0, both equal to `outputs/lasso_coefficients.csv`, with no exception. `python -m pytest checks`: 32 passed. Follow-up on 9 Nov 2026: the selection was exercised in the team's own Chrome (driven by Claude in Chrome on the locally running app): Inspect behaviour → Regularisation showed intercept 148.033 at 0.001; choosing 1 in the dropdown updated the table to intercept 151.166, `hour=00` 0 (marked zero), `hour=06` 1.5286, `hour=07` 35.1593, all equal to `outputs/lasso_coefficients.csv` for alpha = 1.

## I3 - Implementation: the screen recording was produced by the AI assistant (disclosure)

*From the claude.ai session, 9 Nov 2026.*

* **Task:** produce the ~3-minute screen recording required by the brief (page 25): forecast and reveal, inputs table with source times, model comparison, one error inspection, a CSV download.
* **Prompt (summary):** the team asked the assistant to make the recording itself, with on-screen captions, and then asked for a narration script suitable for text-to-speech (numbers, times and abbreviations written out in words) plus suggestions for a closing line.
* **Response excerpt:** the assistant ran the dashboard (commit `ce4726f`) in a headless Chromium browser, drove it with a Playwright script (clicks, scrolling and a drawn mouse pointer), captured the browser frames, burned in English captions with ffmpeg, and added a title card and an end card. Captions were written from the values the app displays at each step (e.g. 664.4 forecast, 681 recorded, MAE 48.96, -57.7% vs baseline, largest error 2012-10-02 08:00, 80% coverage 72.3%).
* **Decision:** the video content and captions are AI-produced. The narration is computer-generated: the team added it in Clipchamp with its text-to-speech feature, using the assistant's narration script, and placed each line on the timeline itself. We used the captions and narration script without changes.
* **Reference:** first version https://youtu.be/gACUjhpPY7w (unlisted), replaced on 30 Dec 2026 by https://youtu.be/LFxu_E5OvT8 (unlisted), which is the one linked from `README.md`. Video source files are not stored in the repository.
* **Verification:** the assistant inspected still frames at each step before and after rendering (screens, caption placement, revealed values). The recorded values match `outputs/predictions.csv` and `outputs/metrics.csv`. The team watched the final narrated video in full before publishing it.
* **Replacement recording (30 Dec 2026):** the team asked the assistant for a complete new video with script, captions and narration, so that the CSV download also shows the downloaded file. The assistant wrote the script, filmed the app (commit `cdf341c`) with Playwright as stills timed to the narration, generated the narration with an offline neural text-to-speech model (Kokoro, voice af_heart), burned in captions identical to the narration, and also made the YouTube thumbnail. The video (3:20) covers the data overview, forecast and reveal for 2012-08-01 08:00 (664 forecast, 681 recorded), the inputs table with source hours, a model switch, the model comparison, a CSV download with the downloaded file shown, the largest-error inspection (2012-10-02 08:00, then a second row), interval coverage, the Lasso path and the history experiment; the end card states that video, captions and narration were produced with AI. Verification: frames sampled at every caption were checked against the narration and against `outputs/` values; narration peak level -1.1 dB; the uploaded video was opened on YouTube and plays with the correct title.

## I4 - Implementation: drafting and completing the written report (disclosure)

*From the claude.ai session, 8-9 Nov 2026.*

* **Task:** write `report.pdf` with the four parts required on page 25 of the brief.
* **Prompt (summary):** the assistant drafted the report from the saved results; on 9 Nov the team asked it to go through the report against the brief so that every required explanation is present.
* **Response excerpt:** the assistant listed the brief's report requirements (pages 3-23 and 25) and compared them with the draft. Missing or partial items were: the target, availability assumption and excluded fields; the missing-input rule; references to app panels and saved files in the Results part; test versus validation for the default; the definition of training time; the Poisson count-law assumption; the difference between the two interval constructions; the interpretation of Lasso signs; and a check for missing inputs in the large-error cases. While checking case 3 (2012-10-09 08:00) against the data, it found that its 24-hour lag came from a public holiday and its 168-hour lag was case 1 (2012-10-02 08:00).
* **Decision:** accepted the additions. The case-3 finding was added to section 4.1 as an observation, with the mechanism (an unusual hour carried forward by the lags) stated as a hypothesis, and as a fourth failure mode with a proposed change in section 4.2.
* **Reference:** `docs/report_draft.md`, `report.pdf` (commits `ec26c7e` and later).
* **Verification:** every added number was recomputed from `data/hour.csv`, `outputs/*.csv`, `outputs/lasso_coefficients.csv` and `models/preprocessor_full.json` (e.g. lag sources of 2012-10-09 08:00: 397 at 2012-10-08 08:00 with `holiday = 1`, 134 at 2012-10-02 08:00; Lasso coefficients at alpha 0.001 and 10; test mean 250.1 vs validation 272.8). The PDF was rebuilt and checked page by page.

## C4 - Checking: independent review by a second AI assistant (some points accepted, some rejected)

*9 Nov 2026.*

* **Task:** get an outside critique of the whole submission before finalising it.
* **Prompt (summary):** the team gave ChatGPT the course page, the brief and the public repository and asked it to act as a strict grader: build a checklist of every requirement, look for leakage and statistical errors, review the report and `ai_log.md`, and rank problems by severity. The prompt itself was drafted with Claude.
* **Response excerpt:** no critical defect and no leakage found; "major" points: the Bayesian $\sigma^2$ is "a plug-in residual-variance estimate" and should be described as such; the default is chosen by "a statistically negligible difference" from Ridge; "independent reproducibility remains unverified". Minor points included: report coverage without sampling uncertainty, clarify that the Poisson independence assumption is not needed for the average log score, and use verbatim prompts in this log. The reviewer stated it executed no code, did not render the PDF and did not watch the recording.
* **Decision:** each point was checked against the code and data with Claude before acting. Accepted: (1) the $\sigma^2$ point is correct; the report (section 2.4) now calls it a plug-in estimate and quantifies the omitted degrees-of-freedom correction (2349.1 to 2361.4, intervals 0.26% wider, validation 80% coverage 71.2% to 71.24%), so it does not explain the undercoverage; the model was not changed (these figures assumed 60 free parameters and were corrected in C5). (2) The near-tie is now stated in the report and next to the comparison table in the app. (3) A full fresh-checkout reproduction was run (see `CHECKS.md`). (4) Day-block bootstrap intervals for coverage were added to section 3.3. (5) The Poisson independence wording was corrected in section 3.2. Not adopted: the reviewer's concerns that the PDF and recording were unchecked, because both had already been checked (the PDF page by page; the video watched in full, I3); and replacing prompt summaries with verbatim transcripts, because most prompts were long, mixed Hebrew and English messages; the summaries state the actual request and the brief asks for the prompt, not a transcript.
* **Reference:** `docs/report_draft.md` sections 2.4, 3.2, 3.3; `app.py::screen_compare`; `CHECKS.md` "Fresh-checkout reproduction".
* **Verification:** fresh clone of `dbabc9c`: all saved result files regenerated identically, 32 checks passed; after the edits, `python -m pytest checks` 32 passed and a headless app run shows the new note on Compare models; bootstrap: Bayesian 80% coverage 72.3%, 95% interval 71.0-73.6% (153 test days, 5,000 draws).
* **Follow-up review (same day):** the reviewer re-checked the fixes in the source and raised two minor points, both accepted: the sentence in section 2.4 attributing the undercoverage to the constant-variance assumption was too definite and was reworded ("an important contributor, although other misspecification may also contribute"); and the bootstrap had to be reproducible, so it is now a script, `coverage_bootstrap.py` (seed 0), writing `outputs/coverage_bootstrap.csv`, which reproduces the four intervals in the report exactly.
* **Third round (with the repository ZIP and the PDF attached):** the reviewer independently recomputed test MAE/RMSE for all five models, coverage and width, the Poisson log score, residuals by hour, the timestamp audit, the lags for 2012-08-01 08:00 and 2012-10-09 08:00, and TV from the raw files, and found no mismatch; it also re-ran `train_evaluate.py`, 26 non-app checks and `coverage_bootstrap.py` with older package versions and reproduced the saved files (Streamlit was not available to it; the six app checks were run by us in the fresh checkout, `CHECKS.md`). Accepted: layout fixes (a repeated table header above section 1.2, small dashboard screenshots, mostly empty pages); each main part now starts on a new page and the screenshots are full width. Rejected as not applicable: the "two different PDF versions" finding, because the team had attached a copy saved before the latest commit; the repository PDF already had the corrected text. The draft banner and date are kept deliberately until submission.

## C5 - Checking: teammate's review with ChatGPT before submission (accepted)

*30 Dec 2026.*

* **Task:** an independent check by the second team member, on his own computer, that the submission is complete and correct.
* **Prompt (summary):** Aviv Oz followed a checklist (drafted with Claude) to install and run the project on Windows, then gave ChatGPT the repository and the report and asked it to verify the saved forecasts and review the report and this log.
* **Response excerpt:** installation, the app and all 32 checks passed on Windows with Python 3.13.1 (26.06 s); 2012-08-01 08:00 gave 664 and, after *Reveal*, 681; an independent recomputation of all 18,160 saved forecasts of the five models matched within tolerance. Three report remarks: in section 2.4 the design matrix has rank 53, not 60, so the corrected noise variance is about 2359.96, not 2361.4; a repeated table header above section 3.3; a mostly empty page after section 2.5. It also noted that the public repository shows the team's ID numbers.
* **Decision:** checked with Claude against the code and data. Accepted (1): $\mathrm{rank}(\Phi) = 53$ was confirmed; the seven dependencies are the three complete one-hot blocks with the intercept, workingday as a function of weekday and holiday, and three previous-hour weather missing flags identical to the previous-hour count flag. Section 2.4 now gives $\mathrm{RSS}/(n-53) = 2360.0$, intervals 0.23% wider, validation 80% coverage unchanged at 71.2%, and explains why the rank deficiency does not affect the forecasts; the conclusion is unchanged. Accepted (2): the section 3.3 table is now typeset as a plain table, which removes the stray header. Not changed (3): the space after section 2.5 comes from starting each main part on a new page, a layout chosen in C4. The ID-number remark is a decision for the team, not a report change.
* **Reference:** `docs/report_draft.md` sections 2.4 and 3.3, `report.pdf`.
* **Verification:** rank, the seven dependent columns, $\mathrm{RSS}/(n-p)$ for $p = 53$ and $60$, and validation coverage under each variance were recomputed from `data/hour.csv` with the project code; the PDF was rebuilt and pages 8, 9 and 12 were inspected.

## C6 - Checking: final requirement-by-requirement audit before submission (gaps corrected)

*30 Dec 2026.*

* **Task:** a last check that every requirement of the brief is met and documented.
* **Prompt (summary):** "go over the assignment one last time and check that everything is up to date, correct and meets the requirements."
* **Response excerpt:** Claude listed the brief's requirements page by page and compared each with the code, saved files, checks, README, report and recording. Three gaps were found: the brief's app checks (page 23) include inspecting a largest error, a CSV download and an invalid selection, but these were only verified by hand; the posterior covariance was symmetrised in code but its symmetry was not asserted; and the report said the tie rule "was not needed" without stating it.
* **Decision:** accepted. Added `test_largest_error_inspection_matches_saved_results`, `test_downloads_contain_displayed_results` (reads the CSV behind each Compare models download) and `test_invalid_date_range_shows_message_not_forecast` to `checks/test_app.py`, and a symmetry assertion to the Bayesian check; section 2.4 now states the tie rule. Models and results unchanged.
* **Reference:** `checks/test_app.py`, `checks/test_metrics.py`, `CHECKS.md`, `docs/report_draft.md` sections 1.3, 2.4 and 4.3, `report.pdf`.
* **Verification:** `python -m pytest checks`: 35 passed; the PDF was rebuilt and the changed pages inspected.

---

*Template for further records:*

```
## <ID> - <Design | Implementation | Checking>: <title>
* Task:
* Prompt:
* Response excerpt:
* Decision (accepted / corrected / rejected, and why):
* Code / change reference (file, commit):
* Verification executed and outcome:
```
