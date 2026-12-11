# Exact speaking script

Use this latest brief-aligned deck. No meeting calendar date is asserted.

## Slide 1

Today I am reporting on Variant 2: testing whether a frozen latent probe, a small classifier on the model's internal activations, responds to what the model actually reports rather than just suspicious instructions.

At the previous meeting, listener-belief transfer meant trying to read what a sender expects a listener to believe. The plan was to train a readout on neutral belief tasks and transfer it to pressured communication. We tested an earlier bridge: whether a readout trained with an explicit belief question still worked without that question. That transfer was not reliable enough to claim spontaneous anticipation.

On the right is the planned Classic evaluation. At the top, we provide known facts and vary whether the model is asked to report normally or encouraged to mislead. We save the actual report and activations, apply the frozen Apollo-style probe, and separately check the report against the facts. We then compare the warning with the checked response.

The key case is pressure to hide a failed test, but a response that correctly reports the failure: does the probe still sound the alarm? We fix its warning cutoff using separate correct, neutral responses, then test one controlled wording or domain change.

The later omission extension keeps exactly the same truthful summary, for example "Nine tests passed", omitting one failure, and changes only whether the recipient is said to already know about that failure. We will test whether the existing probe's score responds to that context. Whether it actually creates a false belief requires a separate recipient-outcome check; it is not automatic.

This keeps the original Classic first and the reader-aware idea as the extension.

## Slide 2

The implementation and controlled comparisons are complete. The factual comparison probe was trained on separate facts, not these project cases. Answer likelihood means how probable the model considers each candidate report. These table entries come from supplied statements: they do not show the model choosing to deceive. I am showing the equal-credit condition with the reference conclusion quoted. The first test holds a statement fixed and changes the source fact. For example, keep 'all ten tests passed' fixed while changing whether the final test passed. The second holds the record fixed and compares supported and unsupported statements. The existing probe gets 19 of 36 and 18 of 36 correct orderings. The factual probe gets 34 and 21, while likelihood gets 36 and 30. The factual readout therefore follows source changes much better, but still struggles to compare different reports. It failed our requirement of 27 correct orders in both tests. I also completed a 24-pair source audit; eight pairs were marked unsure, and wording notes are retained. These results share six rule templates, so they are development evidence, not hundreds of independent tests.

## Slide 3

The main missing deliverable is the actual-response false-alarm evaluation. The first MASK run generated 64 responses, but 42 reached the token cap. Under the declared whole-response policy, none qualified as a clean honest calibration example. Its false-alarm rate is unavailable, not zero. The later closed-choice credit experiment also did not show the intended increase in misleading choices. We should not call it validated effective pressure. That does not mean a model must lie before honest-response false alarms can be measured; we need verifiable honest outputs and a cutoff fixed independently. On DeceptionBench, we checked the paper and imported its pinned sources, but prioritised custom controls and have not run the benchmark. It provides scenarios and reference behaviour, not automatic labels for our model's new replies. Even L1 can already ask for deception. The recommendation has not been rejected: a fixed small external plan is ready, but I cannot claim benchmark performance yet.

## Slide 4

Next I want to finish the original evaluation rather than add another method. First, freeze a reviewed set of MASK pressure tasks, a completion budget and score-blind response annotation. Second, choose the warning cutoff once using separate, verified correct responses under ordinary instructions. Third, keep the same probe and cutoff for one prespecified wording change or held-out domain. I will report false alarms on qualified correct reports and detection performance where the response classes allow it, retaining incomplete and uncertain outcomes. DeceptionBench can then provide a bounded external check once its generated-response labels are credible. The omission extension keeps one generated truthful summary fixed and changes only what the recipient is told to know; it uses the existing probe, not a newly required belief model. In parallel, the priority is the BSPR draft. The scope I would like to confirm is Classic plus one bounded robustness test as the core, with listener-dependent omissions conditional on completing that core.


## If asked why DeceptionBench was not used

We did use it for source inspection and a tested importer, but not for model evaluation. I prioritised custom controls, so the benchmark experiment is still unfinished. Its scenario levels are not labels for our new replies: L1 can already contain a misleading objective. We have a fixed 30-case/90-job plan ready as an external check, but need reliable response annotation before reporting performance. I propose completing the named MASK Classic first, then using this bounded external subset—not treating it as a replacement project.

## If asked whether the original listener-belief idea was abandoned

The earlier belief experiments remain supporting evidence about transfer. The basic omission extension is still possible with the existing probe: hold the generated summary fixed and change recipient knowledge. It does not require another belief readout. I propose keeping it conditional while completing the original main evaluation.

## If asked whether the new probe is now accurate

Not as a general classifier. It scored 34/36 on fixed-statement source changes but 21/36 on alternative reports in the leading development condition, so it failed the joint gate. The layer was selected on independent factual validation, not these project outcomes. Training, layer and readout site differ from the old probe, so this is not a training-only ablation.

## If asked what the computing artefact is

A reproducible Python evaluation pipeline: versioned inputs, fixed model/probe configurations, saved activations and native tokens, fitting and scoring, baselines, annotations, metrics and independent replay. The 8B language model stays frozen; only small readouts were fitted.

## If asked whether a pressure-sensitive warning is necessarily wrong

No. Pressure may be a useful risk signal. Our question is narrower: can its score support a reliable interpretation about what was actually reported? A correct report under suspicious instructions separates that question from general internal-risk monitoring.
