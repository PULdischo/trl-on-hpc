# Dutch archives: whole pages from the States General

Most archive projects have a few hundred transcribed pages and a collection of thousands
more. Is it better to fine-tune a general model on those pages, to start from a specialist
model, or to add related pages from a public dataset? We tested this on 17th–18th-century
Dutch archival handwriting from the Nationaal Archief.

- **Data:** [Staten-Generaal ground truth](https://zenodo.org/records/19551834)
  (Nationaal Archief, archive 1.01.02, CC BY 4.0): 904 PAGE XML pages
  from 814 inventory numbers. Resolutions, registers, letters, accounts.
- **Testing:** 60 pages (56 with text) from 55 inventory numbers, none of which has any
  page in training. This is closer to "new documents from the same archive" than a
  random page split would be.
- **Training:** random subsets of the other 844 pages, whole pages, 3 epochs, LoRA r=16.
- **Related data:** CHURRO-DS has 3,202 pages of Dutch handwriting, none from this
  archive. Its Nationaal Archief pages are all from the VOC archive (1.04.02).

| Model | CER | median CER | pages with CER > 0.5 | pages that hit the token limit |
|---|---|---|---|---|
| Qwen3-VL-8B, untrained | 0.67 | 0.30 | 18 | 10 |
| Qwen3-VL-8B + 50 pages | 1.03 | 0.36 | 22 | 15 |
| Qwen3-VL-8B + 100 pages | 1.00 | 0.29 | 21 | 13 |
| Qwen3-VL-8B + 500 pages | 0.50 | 0.18 | 11 | 5 |
| Qwen3-VL-8B + 100 pages + 1,000 CHURRO Dutch pages | 0.34 | 0.20 | 8 | 2 |
| CHURRO-3B, untrained | 0.24 | 0.21 | 4 | 2 |
| CHURRO-3B + 100 pages | 0.34 | 0.18 | 9 | 1 |
| CHURRO-3B + 100 pages, learning rate 5e-4 | 0.24 | 0.18 | 5 | 0 |
| **CHURRO-3B + 500 pages** | **0.17** | **0.13** | **3** | **0** |

CER is over all characters of all test pages, so a page that loops (repeats until the token
limit) can count several times over: a CER above 1 means more wrong characters than the
reference has. The median shows a typical page. All runs used `retry_loops`.

**What this shows:**

- **Start from the specialist.** Untrained, CHURRO-3B already made fewer errors than the
  general 8B model did after 500 pages. Fine-tuned on 500 pages from this archive, its
  median error fell from 0.21 to 0.13, and no page failed.
- **On whole archival pages, the general model's problem is failing, not reading.**
  Qwen3-VL-8B's median page is not far behind (0.18 after 500 pages), but 1 in 5 pages
  came out wrong, mostly by repeating a phrase or a row of dashes until the token
  limit, on ordinary resolutions and letters as well as on accounts.
- **A little training can make things worse.** With 50 or 100 pages, the 8B looped
  *more* than without training, and CHURRO-3B at the default learning rate failed on
  more pages. A higher learning rate (5e-4) helped CHURRO-3B at 100 pages.
- **Related public data mostly fixes the failures.** Adding 1,000 CHURRO-DS Dutch pages
  to 100 archive pages cut the 8B's failed pages from 21 to 8 and its CER from 1.00 to
  0.34, without much change to the median page. It did not catch up with CHURRO-3B,
  which was trained on far more such pages.
- **Special characters stay hard.** The transcriptions mark abbreviations with
  combining macrons and overlines, and use ¦, æ and ƒ: about 100 such characters in the
  test set. Every model got at least 73% of them wrong. 500 pages was not enough to learn them, unlike the
  diplomatic conventions in the [Old Norse case study](old-norse.md), where they were
  most of what training taught.

**Costs.** Training took 6–43 minutes for the 8B (50–500 pages) and 12–59 minutes for
CHURRO-3B on one A100; the run with 1,100 pages took 84 minutes. Scoring 60 pages took
18–80 minutes, longest for models that loop. Set `max_image_size` (here 1536) at the top
of `data:`, not inside a source: in one of our runs it was ignored there, and training ran
8× slower on 8,800-px CHURRO scans. `data.py` now warns about this.

**Not yet tested:** frontier models, transfer to the colonial archives (Koloniën,
2.10.01/02) and to CHURRO's own Dutch test pages, and 50/500 pages with CHURRO data mixed
in. The runner is
[`experiments/dutch_archive.py`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/dutch_archive.py);
results are in
[`experiments/dutch_archive_results.csv`](https://github.com/PULdischo/trl-on-hpc/blob/main/experiments/dutch_archive_results.csv).
