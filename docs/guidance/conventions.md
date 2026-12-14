---
use_cases: [N4]
---

# Choose your transcription conventions

Fine-tuning teaches a model to transcribe the way your training pages are transcribed:
which letters to keep, which abbreviations to expand, where to break lines. Decide these
rules before you transcribe the training pages, and apply them the same way on every
page.

On this page, you will:

- see how much the choice of conventions matters, from our experiments,
- go through the decisions to make before you transcribe,
- combine data transcribed under different rules,
- check how well a model follows your conventions,
- see what an existing edition can and cannot do as training data.

## Why conventions matter more than you might expect

Most of what fine-tuning added in our case studies was the transcription rules, not the
ability to read the script.

- **Icelandic print from 1834.** Untrained models read the Fraktur type well, but wrote
  modern spelling: none of the 2,359 long s (*ſ*) on the test pages, and *ð* where the
  book prints *d*. 86% of these letters were wrong. After training on 179 pages, 2% were
  wrong ([case study](../case-studies/icelandic-print.md)).
- **Old Norse manuscripts.** Frontier models with three example lines in the prompt got
  69–76% of the special letters and abbreviation marks wrong. Qwen3-VL-8B, trained on 8
  pages of a strictly diplomatic transcription, got 21% wrong, and 13% with more data
  ([case study](../case-studies/old-norse.md)).

So if you want modernized text, an untrained model or a frontier model may already give
you most of it. If you want the page as written, plan to train on a few dozen transcribed
pages.

## Decide the rules before you transcribe

A *diplomatic* transcription records what is on the page: original spelling, special
letters, abbreviation marks, line breaks. A *normalized* transcription modernizes some of
these. Most projects sit between the two. Decide each of the following, and write the
decision down with one example:

- **Special letters.** Keep long s (*ſ*), *r rotunda* (*ꝛ*), *thorn* and similar, or write
  the modern letter?
- **Abbreviations.** Keep the mark (*ꝑ*, a macron over a vowel), or expand them
  (*per*, *-um*)? A model can learn either. It cannot reliably learn a mix, such as
  expanding the common ones only.
- **Line breaks and hyphenation.** Line-level models keep line breaks by nature. For
  whole pages, decide whether words broken across lines are joined, and whether line
  breaks are kept.
- **Spelling, capitals and punctuation.** As written, or modernized?
- **Deletions, insertions and uncertain readings.** If you mark them, use one simple
  convention, such as `[...]` for an illegible word, and use it everywhere. Markup used on
  a few pages only teaches the model to add it at random.
- **What to leave out.** Marginalia, page numbers, catchwords, stamps. For ALTO and PAGE
  XML, `include_types` and `exclude_types` in the config choose regions by type (see
  [Prepare your data](../data.md)).

/// note | Consistency matters more than which rule you pick
The model reproduces the rules it sees most often. If two transcribers expand
abbreviations differently, the model will do both, at random. Check a sample of each
person's pages against the written rules before training.
///

## Combine data transcribed under different rules

Extra training data from [HTR-United](https://htr-united.github.io) or CHURRO-DS helps
most when it follows your rules. When it differs only in which characters it uses, convert
it with `char_map` in that source's block of the config. This works for ALTO and PAGE
XML sources:

```yaml
data:
  sources:
    - source: xml
      path: data/other_project
      char_map: {"ſ": "s", "ꝛ": "r"}   # their character: your character
```

To find such differences, compare how often each character occurs in the two sources.

In the Old Norse case study, converting one dataset's letters this way and adding its
2,363 lines cut the error rate on its manuscript from 0.18 to 0.08
([details](../case-studies/old-norse.md)). Differences that are not one character for
another, such as expanded versus kept abbreviations, cannot be converted this way. Leave
that data out, or test whether it helps on your own test pages.

## Store each character one way

The same letter can be stored in more than one way. *é* can be one character, or *e*
followed by a combining accent. They look identical, but a model trained on one form is
scored as wrong when it writes the other. This matters most for scripts with many marks:
vowel points in Hebrew and Arabic, stacked diacritics, and medieval abbreviation marks.

- Pick one form for the training data. NFC, which uses a single character wherever one
  exists, is the usual choice. Python's `unicodedata.normalize("NFC", text)` converts
  text to it.
- Add `unicode_normalize: NFC` under `predict` in the config, so scores compare both texts
  in that form (see [the config file](../reference/config.md#predict)).
- For letters with no standard Unicode character, [MUFI](https://mufi.info) assigns
  code points in the Private Use Area. Use them if your project already does; the model
  learns them from your examples like any other character. Prefer a standard character
  where one exists, because Private Use characters display only in fonts that support
  them, such as Junicode.

## Check how well the model follows your rules

The CER, the share of characters wrong, mixes up misreadings and convention errors.
`analysis.py` separates them by kind of character: plain letters, special letters, and
abbreviation marks. Run it on any predictions file from `predict.py`:

```bash
python analysis.py predictions/<config>__<run>__test.jsonl
```

Replace `<config>` and `<run>` with the names in your predictions file. If special letters
or marks are wrong much more often than plain letters, the model has not learned your
conventions yet: add training pages that use them.

For whole pages, the summary of each prediction run also gives `bow_error`: the share of
words wrong, ignoring their order. When it is much lower than the CER, the model reads the
words but puts regions in a different order from your transcription, for example a
marginal note first.

## Use an existing edition

A published edition is a tempting source of training text. What works:

- **Page by page.** If you can split the edition's text at page breaks, pair each page's
  text with its page image, as in the [folder layout](../data.md), and train a page-level
  model. Our [Icelandic print case study](../case-studies/icelandic-print.md) did this with
  a transcription published page by page.
- **Expect the edition's conventions.** Editions often expand abbreviations, modernize
  punctuation and drop line breaks. A model trained on an edition learns those choices.
  That may be what you want; if not, use the edition only for checking.

What does not work yet: aligning an edition's running text to the individual lines of a
page. Line-level training needs each line's text, and these tools cannot yet find line
boundaries in an edition's text.

## Summary

- Fine-tuning mainly teaches your transcription rules; choose them before you transcribe.
- Write the rules down with examples, and check that every transcriber follows them.
- Use `char_map` to bring other datasets' characters in line with yours.
- Store text in one Unicode form, and set `unicode_normalize` for scoring.
- Use `analysis.py` to see whether the model follows your rules.

Next, read [Correct in eScriptorium](../escriptorium.md) to grow your training data from
the model's own output, or [How much data and time](how-much-data.md) to plan how many
pages to transcribe.
