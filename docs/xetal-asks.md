# Asks for X_eTaL

Features the ML demos and libraries need that X_eTaL does not have
yet, and bugs they uncovered. This repo does not change X_eTaL: each
ask is filed here (and taken to `../X_eTaL`), the demo or library uses
the workaround noted below or waits, and the workaround is removed
when the ask lands in the X_eTaL commit this repo pins (`XETAL_COMMIT`).

Each entry: status, kind (feature, bug or speed), which demos or
libraries need it, why, a minimal repro or example, and the
workaround in use. The status is X_eTaL's own word for it, from its
ledger (`docs/asks.md` and `asks.toml` in X_eTaL, read from the pinned
copy in `work/xetal`): **landed**, **partly landed**, **planned**,
**declined** (with X_eTaL's reason: the workaround here is then
permanent unless that decision changes), **new** (taken to X_eTaL, not
yet triaged), or here only **not yet taken** (filed here, still to be
added to X_eTaL's ledger: see the last section). `scripts/check-asks.py`
(in the gate, `just check-asks`) checks that every ask here is in the
pinned ledger with the same status, or is marked not yet taken, and
that the ledger has none of ours this file lacks. Asks first filed by
a sibling repo are copied here with this repo's users named, so this
list stands on its own.

| # | Status | Kind | Ask | Demos, libraries | Workaround |
| - | ------ | ---- | --- | ---------------- | ---------- |
| M1 | landed | feature | `.xtlm` macro libraries: in X_eTaL v0.1.0 (`lib/Macros.xtlm`, `Combinators.xtlm`, the system macros of `System.xtlm`) | Net (`net:n_etwork<`), the net-macro demo | none left: saga 3 can start |
| M2 | landed | feature | `xetal expand FILE`: the program after macro expansion, in X_eTaL v0.1.0 | Net, net-macro | none left |
| M3 | landed | speed | `'+ '* i_nner` (matrix product) and `t_able`: fixed in X_eTaL v0.1.0; here the dense benchmark went from 804 ms to 145 ms and the CNN program from 1.5 s to 0.3 s (docs/speed.md) | ternary-net, cnn-digits, NN (`nn:d_ense`) | none needed; the pages keep their small maps |
| M4 | landed | feature | Grade per row (top-k along an axis): landed as the rank form (X_eTaL's A10, step 148, pinned here at 49c00785): `1 'g_rade r_ank M` grades each row (`g_rade_2 M` still grades the columns as items, by A6) | moe-router, Learn (`k_nn`), Sample (`t_op`) | still in place, to drop (Backlog): the row maximum as a mask, taken out, then the maximum again |
| M5 | planned | feature | `xetal-play`: arrays in and out without text, or a session kept between runs (v0.1.0 adds an interactive run that waits for typed lines, not arrays) | every page | programs written with literal arrays or data files; printed `r_avel` lines parsed |
| M6 | partly landed | speed | Whole-array arithmetic: fast enough for every demo here since abb8274; vector kernels are planned (X_eTaL's Saga 22) | all | none |
| M7 | landed | bug | Long Int literal strands read in quadratic time: fixed | moe-router (word numbers) | removed |
| M8 | landed | feature | Float literals with an exponent (`1.5e-5`) | NN (`1e-12`), attention (`1e9`) | none |
| M9 | landed | bug | A Bool bound to a name in arithmetic: works in X_eTaL v0.1.0 (`a := 1 2 > 0` then `1 * a` gives `1 1`) | masks | none left (no demo here carried the workaround) |
| M10 | landed | feature | `e_ach` returning an array per item: `e_ach` stays scalar-only (B14); mix landed (A9, step 147, pinned here at 49c00785): `m_ix '{ i -> i * 1 2 3 } m_ap 1 2` is the 2 by 3 array | cnn-digits (the ten digits, one number per call), a per-row grade | still in place, to drop (Backlog): one `e_ach` per number wanted |
| M11 | landed | feature | A macro's text names its own library as `m:`, rewritten to the alias the caller imported it under (X_eTaL's MC33, step 171, pinned here at 49c00785; our repro below gives 14). Another library's alias is still the caller's to choose: a macro library reaches one through its own `.xtl` half, which imports it | Net (its networks call NN and Activations) | still in place, to drop (Backlog): Net's expansion says `nn:` and `act:`, and the page tells the reader to import them under those aliases; Net gains a `.xtl` half that calls them, named `m:` |
| M12 | declined | feature | Shapes in types: a matrix's type is `Float`, so code can be well-typed and shape-wrong (a spec saying 4 outputs against a 3-column weight array ran and answered); `r_eshape` repeats or cuts data silently. Asked in three sizes: a shape ascription built-in now, rank in types next, sized types as research X_eTaL declined it (T7: array types are rank-erased, shapes are checked at run time; T4: no annotations in v0) | Net (its models check at load instead), every demo | the Net macros write run-time checks that stop with an error naming the layer |
| M13 | landed | feature | A state of several arrays for `p_ower`: tuples with destructuring, then records (first asked by X_eTaL-demos; on X_eTaL's wish list as named records). Tuples through `p_ower` landed in X_eTaL 96060b5 and patterns in d284a8c, pinned here 2026-10-08: train-live's and Net's training state is a tuple taken apart by name (step tuple-state). Boxes already carry arrays of different shapes and one element type, by position; tuples would carry mixed types, by name | train-live (Adam's state), net-train-macro | none left |
| M14 | planned | bug | `xetal_play::run` collects a run's `[]S_HOW` pictures in state shared across threads (`xetal_store::take_shown()`), so two runs at once take each other's pictures: a run can come back with none, or with another's (X_eTaL step 167 (pictures-per-run)) | backprop, train-live, net-macro (their Rust tests, which cargo runs in parallel; a page runs one program at a time) | `microscope::run` runs one program at a time behind a lock |
| M15 | planned | feature | `xetal doc --out` names every site "X_eTaL doc" (the page titles, the sidebar's heading): a sibling's site cannot say whose it is; asked: a `--title` option (X_eTaL step 168 (doc-title: `xetal doc --out DIR --title TEXT`)) | the cross-reference (pages/doc) | none: the catalog, the cards and the pages' footers say what the site is |
| M16 | planned | speed | The matrix product runs at about 85 ns a multiply-add: `(8 9 r_eshape ...) '+ '* i_nner 9 33800 r_eshape ...` and `(8 33800 r_eshape ...) '+ '* i_nner o_\ 9 33800 r_eshape ...` (2.4 million multiply-adds each, one with many short sums, one with few long ones) both take about 0.2 s, printed results included; the outer product `t_able` of 270,400 results takes 30 ms (X_eTaL Saga 22, speed (vector kernels)) | cnn-backprop (the convolution and the filters' gradient are most of a step); icl-trained (one forward pass of its 4-layer, 64-wide transformer over a 40-token prompt takes about 0.25 s, a 41 x 64 by 64 x 64 product 16 ms); icl-vs-finetune (a request through the memory's in-context model about 0.4 s) | 600 digits and 20 a step, not more; icl-trained takes its model apart on 8 prompts of each kind, not the paper's 200; icl-vs-finetune's page asks one request at a time |
| M17 | landed | feature | A macro argument that holds X_eTaL code is drawn as typed: `xetal render --html -e '@ pipe:p_ipe< "x \|> 2 * it"'` gives one `c-string` span, so a pipeline's stages are the only code on a page not decorated (ST4 says the code a macro parses from a string stays ASCII, drawn decorated by the renderers; the renderers do not yet) | Flow (then Pipeline), its page on the libraries' site; answered at the pin 4453400b by X_eTaL's code strings (`c"..."`, ST5; `\|>` and `$` drawn, S13, S14), Flow's pipelines now code strings drawn as code | none left: Flow's pipelines are code strings, drawn and checked as code (the site's test leaves out only plain strings' text, drawn as typed as it should be) |
| M18 | planned | feature | A code string's escapes and X_eTaL's backslash names: `o_\\` in `c"..."` is `error[bad-string]: unknown escape`; asked: the linter or the error points to `c#"..."#` (X_eTaL step 170 (code-string-escape-hint)) | pipelines (attention) | write the pipeline `c#"..."#` |
| M19 | landed | feature | The libm builtins: `t_anh`, `e_rf` (and `e_rfc`), `s_qrt`, `e_xpm1`, `l_og1p` beside `s_in`, `c_os`, `a_tan`, `e_xp`, `l_og`, by the rule that a builtin is what libm gives at full accuracy and a library cannot write as well (tanh from `e_xp` cancels near 0, `^ 0.5` is not the correctly rounded sqrt, erf has no closed form); the rest of trigonometry and the special functions are libraries (X_eTaL-libraries, E4 and E5). Nothing leaves the base language (landed in X_eTaL's 4aedfb12, step 169, pinned here at abdd371d: `t_anh` exact near 0 and 1 without overflow at 1000) | Activations (planned: tanh, GELU, Mish, the exact GELU), NN (`t_anh`), Integrals' gelu demo, Equations' `sqrt`; X_eTaL-libraries' X22 asks for `t_anh` too | none left: Activations' `act:t_anh` is the builtin, its exact GELU uses `e_rf` (the private `2 s_igmoid(2x) - 1` and Abramowitz and Stegun erf gone) |
| M20 | landed | feature | N-wise reduction, APL2's `N f/ V`: landed as `n 'f n_wise v` (X_eTaL's B21, step 172, pinned here at 49c00785): `2 '- n_wise 1 3 6` gives `2 3`, `-2 '- n_wise` the differences in reading order, `3 '+ n_wise` moving sums | the user's question (2026-10-27); pipelines and the diffusion sampler (the steps' differences), Conv's windows along one axis, the training curves' moving averages | none here: no demo or library used Lists' `li:d_eltas` or `li:w_indows` |
| M21 | landed | bug | The expansion's reflow (D159) broke a long line inside a lambda's parameter tuple, where the parser took no line break, so a valid one-line expansion was refused (Net's `t_rain<` for four layers, or a gated two-layer one once its fresh names passed `g9`). Landed in X_eTaL's step 272 (reflow-params, pinned here at d1ba8a22): the parser takes a line break inside a lambda's parameter `( )`, as S2 says of any `( )`, and an expansion's layout is kept only when it parses where the macro's text did (D243) | Net (`t_rain<`, `g_radient<`) | none now: Net's step took its state as one parameter and took it apart on its first line until step m21-unwind (2026-12-08) dropped it |
| M22 | not yet taken | bug | A relative `.xtln` path given to `[]X_GET` inside a library function is found beside the library's file, not beside the program that runs (the reference: "a relative file is found beside the program"); and inside a function a bare `0` in the example stays any number, so the read is refused (`xtln-type`) | Blocks (`bk:s_chema`, `bk:f_rom`), the Model Lab's recipes | the program reads the recipe at its top level, `bk:f_rom (file, entry) []X_GET bk:s_chema 0`; the library does no I/O |
| M23 | not yet taken | bug | The float built-ins `e_xp`, `l_og` and `t_anh` give other last bits in the browser (WebAssembly, Rust's libm port) than natively (the platform's libm), so a page and `xetal run` of the same program part ways wherever training amplifies a last bit; `s_qrt` agrees. Asked: one implementation on every target (the `libm` crate, which M19 already uses for `e_rf`), so a program gives the same bits everywhere | the Model Lab's adapt.xtl and its page (`all, on B`: 0.38 of task B on the command line, 0.84 in Chromium), every page that claims the command line's numbers | the pages' parity tests run natively; a measurement must not turn on a last bit: the Model Lab's adapt.xtl fits at 0.01, where a start moved by 1e-9 gives the same tables (a page test), and sweep.xtl prints its run to 10 places (the nightly of 2026-12-29 failed on both, their baselines recorded on Linux and run on macOS) |
## Details

### M1, M2: macro libraries and seeing an expansion (landed)

X_eTaL v0.1.0 has `.xtlm` macro libraries (MC10 to MC30: a macro is a
function from the source text left and right of its call to new
source; hooks such as `[]R_EJECT` report a bad argument at the call;
hygiene is by choice: a macro's own names come from `[]G_ENSYM`, MC30)
and `xetal expand FILE`. `libs/Net` is built on
them: `"2 2 relu 2 softmax" net:n_etwork< "w1 w2"` becomes
`{ x -> nn:s_oftmax (nn:r_elu x nn:d_ense w1) nn:d_ense w2 }`, and its
tests pin every expansion.

### M11: naming a library from a macro's text (landed)

```
# T.xtl:   l:d_ouble := { x -> x * 2 }
# T.xtlm:  m:t_wice< := { @ e -> "m:d_ouble (" c_at e c_at ")" }
"zz:" u_se< "T"
@ zz:t_wice< "3 + 4"
error[unknown-namespace]: no library is imported as m: here
```

The macro's `m:` is rewritten at the call (`zz:t_wice<`) but not in the
text it gives, and the text may not import, so the only way to call a
library function from an expansion is to write a fixed alias and ask
the caller to import under it. Net writes `nn:`. Ask: rewrite `m:` in
a macro's text to the importer's alias (for the library's own `.xtl`
half), or let a macro name a library it imports (a hook giving the
caller's alias for it). X_eTaL-libraries filed the same as its X14.

Landed (MC33, step 171): `m:` in a macro's text is rewritten to the
caller's alias, so the repro above gives 14 at the pin. A macro still
cannot name another library by the caller's alias; Net will call NN
and Activations through a `.xtl` half of its own (Backlog).

### M3: matrix product speed (landed)

The networks are matrix products. At abb8274 four products of a
1024 x 16 by a 16 x 16 matrix (about a million multiply-adds) took
0.8 s, about 770 ns per multiply-add, and `t_able` about 620 ns per
cell: a regression from 06d39fa that X_eTaL-demos filed and X_eTaL's
Saga 30 fixed. At X_eTaL v0.1.0 the same program takes 145 ms and
every ML workload here runs 4 to 6 times faster (`just bench-check`,
docs/speed.md).

### M4: grade per row (landed)

```
$ xetal eval -e "M := 2 4 r_eshape 0.1 0.5 0.3 0.9 0.7 0.2 0.8 0.1
g_rade_2 M"
1 3 2 4
```

grades the columns as items; a top-k per row needs each row graded
(`'g_rade e_ach_1 M` is refused: e_ach needs a single value from each
call). Ask: a grade along an axis per row, so top-k is `k t_ake_2` of
it. Workaround in moe-router: the largest of each row as a mask, taken
out, then the largest again.

Landed (A10, step 148) as the rank form: `1 'g_rade r_ank M` grades
each row: `1 3 2 4` and `4 2 1 3` for the matrix above. The masks
stay until a step drops them (Backlog).

### M12: shapes in types

```
a1 := 3 3 r_eshape 0.5
u:f_wd := "2 4 softmax" net:n_etwork< "a1"    # the spec says 4 outputs
u:f_wd 1 2 r_eshape 1.0                        # runs: three numbers
2 3 r_eshape 1 2                               # 1 2 1 / 2 1 2: data repeated to fit
```

Inference sees `Float -> Float` and has nothing to object to: a
matrix's type carries no shape, and `r_eshape` makes any data fit.
The Net library closes the gap by writing run-time checks into the
code its macros produce (a file's count at load, `net:s_hapes<`),
which is the best a library can do. Asked, in rising size:

1. A shape ascription built-in (`x :> 3 4`, say): checks at run time,
   stops with an error that names the expected and actual shapes, and
   gives a future checker a place to hang a type. Cheap, and what the
   generated code wants today.
2. Rank in types (vector, matrix, cube), the first typed step.
3. Sized types (sizes as literals and variables with linear
   arithmetic, data-dependent sizes existential with a coercion, as
   Futhark's): the real fix, and a large change (every inferred type
   changes, programs that reshape from computed vectors need
   coercions, broadcasting needs typing rules). Research, with this
   library and the ML demos as the motivating case.

### M14: pictures from runs at once

Two threads each run `"p:" u_se< "Plot"` then `c := p:l_ine! 1.0 2.0
3.0` with `xetal_play::run`: now and then one run returns two
pictures and the other none (seen in backprop's web tests, 1 run in 2
with cargo's parallel tests). The pictures should belong to the run,
as its output does. Workaround: one program at a time, behind a lock
in `shared/microscope/src/run.rs`.

### M15: a title for a doc site

`xetal doc --out DIR FILES` writes every page's title as "NAME -
X_eTaL doc" and heads the sidebar "X_eTaL doc", so this repository's
cross-reference (pages/doc, live at /doc) says it is X_eTaL's. Asked:
a `--title TEXT` option (the sidebar's heading and the titles'
suffix). Repro: `xetal doc --out d lib.xtl && grep -o "<title>[^<]*" d/index.html`
gives "index - X_eTaL doc". Workaround: none needed to work; the
catalog, the demo cards and every page's footer link it as "the
cross-reference".

### M16: the matrix product's speed

At the pinned X_eTaL a matrix product costs about 85 ns a
multiply-add, whatever its shape: `(8 9 r_eshape ...) '+ '* i_nner 9
33800 r_eshape ...` (270,400 results of 9 terms) and `(8 33800
r_eshape ...) '+ '* i_nner o_\ 9 33800 r_eshape ...` (72 results of
33,800 terms) are both about 0.2 s, 2.4 million multiply-adds each.
CNN training's step on 20 digits is about 0.4 s natively and 1.6 s in
the browser, mostly two such products; the demo uses 600 digits, not
MNIST's 60,000. (M3 brought it from about 700 ns at abb8274.) Workaround: smaller data. icl-trained (2026-11-27): a 41 x 64 by 64 x 64 product takes 16
ms, about 95 ns a multiply-add, so one forward pass of its 4-layer,
64-wide transformer over a 40-token prompt is about 0.25 s natively;
it takes its models apart on 8 prompts of each kind, where the paper
used 100 to 200, and the page's gate search is 24 runs.
icl-vs-finetune (2026-11-30): the same transformer on a 17-row prompt
(2.9 million multiply-adds) takes about 0.4 s a request, so its page
asks one request at a time and every held-out token (700 requests,
about 5 minutes) is measured by the command line.

### M17: a macro's code argument drawn decorated

A pipeline's stages are X_eTaL written inside a string,
`@ pipe:p_ipe< "x |> 2 * it : m |> n_eg"`, and X_eTaL ST4 says the code
a macro parses from a string stays ASCII by convention, drawn decorated
by the renderers. The pinned renderer draws the whole argument as one
string: `xetal render --html -e '@ pipe:p_ipe< "x |> 2 * it"'` gives
`<span class="c-string">"x |> 2 * it"</span>`, so on the libraries'
site a pipeline is the one code on a page shown as typed, while the
expansion beside it is decorated. Asked: a way for a macro library to
say that its argument is code (a `## argument: code` line in the doc
block, as `## binds:` declares an anaphor), which the renderers then
draw decorated stage by stage, `|>`, ` : name` and ` [N O]` as they
are. Workaround: none; the site's test
(`pages_show_xetal_rendered_not_typed`) leaves string spans out.
X_eTaL took it the same day as its step 111, code strings (decided
with the user): `c"..."` with the usual escapes and raw `cr"..."` /
`cr#"..."#`, the same Char vector as a plain string (no new type, no
macro change), the rendered view drawing the inside as code where it
lexes. When it lands and this repository re-pins, the pipelines are
written `@ pipe:p_ipe< cr"..."` and the site's test takes string
spans in again. Landed (2026-10-18, pin 4453400b): `cr"..."` was
dropped for `c"..."` and `c#"..."#`; Flow's pipelines are written
`@ flow:p_ipe< c"..."`, drawn as code with `|>` and `$` as triangles
(S13, S14), and the site's test checks the triangles on Flow's page
(a plain string's text stays out of its typed-spelling check). Flow
and Net declare `## uses: parsed`. At the pin f7848d00 (X_eTaL step 112) every code string's inside is
lexed with the file: Flow's refusals of text that does not lex
(`$ m-1`, a stray `$`) are the lexer's, placed at the character; Flow
keeps no `## takes:` line, so its notation is never parsed as code. Its step 110, macro contracts (`## takes:`,
`## uses: copied | parsed`), will have `Pipeline.xtlm` declare
`## uses: parsed`.

### M18: a code string's escapes and X_eTaL's backslash names

X_eTaL's functions may end in `\` (`o_\` transposes, `s_\` scans), and
the escaped code string `c"..."` reads `\` as an escape: the pipelines
demo's attention stage `(Q '+ '* i_nner o_\ K)` in `c"..."` is
`error[bad-string]: unknown escape` at the backslash (placed well, at
pin f7848d00). The verbatim form `c#"..."#` takes it as written, which
the demo uses. Asked: that the linter say so (X_eTaL's string lints,
`escapes-could-be-raw`, do not look at code strings yet), or that the
lexer's error name the way out (`c#"..."#`) when the escape follows a
function name's underscore. Workaround: write such a pipeline
`c#"..."#`.

The pipelines demo (2026-10-19) also bears on two earlier asks: M11
does not touch Flow (a stage is copied with the caller's aliases, so
`nn:`, `cv:` and `at:` in a stage are the caller's own), while Net
still writes a fixed `nn:`; and a bias is a stage of its own, named
(`b nn:b_ias it`, `(1, B) nn:a_ddAxis it`), since X_eTaL adds no
broadcasting (M12, declined). X_eTaL's step 109 (the pipeline macro,
D155) is now shown on this repository's libraries: dense with its
bias, the stable softmax, layer norm, attention and a CNN layer, each
checked against plain X_eTaL (`demos/pipelines/`).

### M19: the libm builtins, and what is a builtin at all (landed)

Planning the Activations library (2026-10-23) raised where
mathematics lives. X_eTaL has `s_in`, `c_os`, `a_tan`, `e_xp`, `l_og`
and `p_i @`; not `t_an`, `a_sin`, `a_cos`, the hyperbolics, `s_qrt`
(everyone writes `^ 0.5`), `l_og2`, `e_rf`:

```
t_anh 0.5     # error[unknown-builtin]: there is no built-in t_anh
e_rf 0.5      # error[unknown-builtin]: there is no built-in e_rf
```

The rule proposed: a builtin is what libm gives at full accuracy and
a library cannot write as well; everything derivable in closed form
from the builtins is a library (X_eTaL-libraries' Trig, E4), and every
approximation of a function without a closed form is a library until
the builtin exists (Special, E5), wrapping the builtin from then on.
Nothing is duplicated and nothing leaves the base language, so no
breaking change is needed (there are no users yet, so one would be
allowed). By that rule the asks are:

- `t_anh`: NN's `2 s_igmoid(2x) - 1` does not overflow at either end
  but cancels near 0 (about 1e-6 relative error at x = 1e-10), and a
  tanh from `e_xp` overflows past 710; `f64::tanh` has neither flaw.
  X_eTaL-libraries' X22 asks for the same.
- `e_rf` and `e_rfc`: the Gauss error function, the normal CDF and
  the exact GELU (`x * (1 + erf(x / sqrt 2)) / 2`), no closed form; a
  library version is a rational approximation at 1.5e-7. Rust's std
  lacks it, the `libm` crate has it (in WASM too).
- `s_qrt`: IEEE's correctly rounded root; `^ 0.5` goes through `powf`.
- `e_xpm1` and `l_og1p`: accuracy near 0 (softplus, log-softmax's
  tails, the tanh above).

Not asked: `t_an`, `a_sin`, `a_cos`, `a_tan2`, `s_inh`, `c_osh`,
`l_og2`, degrees and radians, which a library writes exactly enough
(E4); `g_amma` and the beta function (E5, Lanczos is a library's job
until a builtin is wanted).

### M20: n-wise reduction (landed)

The user asked (2026-10-27) for every pair of letters of a string
boxed, as APL2's `2 ,/ S` shows them, and then the differences
between neighbors' codes, `2 -/ []UCS S`. X_eTaL has the pieces but
not the operator:

```
s := "abdgk"
c := []U_CS s
'{ i -> 2 t_ake (i - 1) d_rop s } m_ap r_ange -1 + t_ally s   # the pairs, boxed
(1 d_rop c) - -1 d_rop c                                      # 1 2 3 4
2 '- r_/ c        # error[type-mismatch]: expected a number, found Int -> a
```

APL2's `N f/ V` reduces each window of N consecutive items with f
(J's `N f/\ V`, BQN's windows (`N` range-left), NumPy's
`sliding_window_view`); a negative N reverses each window, so `_2 -/ V` (APL's high minus 2)
is the differences in reading order, which is what `li:d_eltas`
gives. Asked: the operator under a spelling X_eTaL chooses, the
window's place being the question since `r_/` takes the function on
its left. The pairs as a matrix of rows meanwhile:
`o_\ (2 c_at -1 + t_ally s) r_eshape (-1 d_rop s) c_at 1 d_rop s`.

Landed (B21, step 172): `n 'f n_wise v`, `2 '- n_wise c` the
differences, `-2 '- n_wise c` in reading order, `3 '+ n_wise c` moving
sums.

### M21: the expansion's reflow breaks a lambda's parameters (landed)

Found by step net-gated (2026-12-08). Net's macros write each lambda
on one line, `u:s_tep := { (g1:W1, g2:W2, ..., g13:k) ->`, valid as
written. X_eTaL lays every expansion out before it is compiled
(D159: `xetal-expand`'s `expand_at` passes each call's text through
`xetal_reflow::laid_out`, width 80), and the reflow breaks a long line
at a space inside parentheses, here inside the parameter tuple. The
parser does not take a line break there, so the laid-out text is
refused:

```
u:f_ := { (a, b,
    c) -> a + b + c }       # error[unexpected-token]: `->` separates parameters from the body
x := (1, 2,
  3)                        # fine
(a, b,
  c) := x                   # fine
```

The failure follows the line's length alone: a gated two-layer step
(10 names) works at the start of a file and fails once earlier macros
have numbered its names past `g9`, one column more; a four-layer plain
step fails at the pin. D159 says the reflow keeps the same program;
here it does not. Asked: the reflow never breaks inside a lambda's
parameters (or keeps a line whose laid-out form does not parse), or
the parser takes a break there as it does in other tuples.
Workaround in Net: the step takes one parameter and takes it apart on
its first line.

A proposed fix, written and tested in a scratch clone of `../X_eTaL`
at main 417e162e (this repository does not change X_eTaL): the reflow
marks a parenthesis that follows `{` and whose close is followed by
`->` as a lambda's parameters, and never lays it out or anything
nested in it. 22 lines in `xetal-reflow/src/lay.rs`, and a test in
`tests/layout.rs` (13 names, and a nested pattern) that fails before
it and passes after; the expand component's 65 tests pass, clippy is
clean, and the patched xetal runs the four-layer step that fails at
the pin, and Net's tests. The patch is kept locally at
`work/asks/M21-reflow-params.patch` (gitignored), for `git apply` in
`../X_eTaL`. The other way, the parser taking a break in a lambda's
parameters as it does in other tuples, also works. A line-continuation
mark such as a trailing `\` would not: names such as `o_\` and
`s_\` end in a backslash.

### M22: `[]X_GET` in a library function (not yet taken)

Found by Saga 12 step lab-blocks (2026-12-22). Blocks wanted
`bk:r_ead (file, entry)`, the recipe read from a `.xtln` file. Two
things stop it:

```
# libs/Blocks/src/Blocks.xtl
l:r_ead := { (file, entry) -> (file, entry) []X_GET (("width", 0), ("blocks", 1 1 r_eshape 0)) }
# error[xtln-type]: []X_GET reads a value of type ((Char, a), (Char, b)),
#   not known where the program is compiled
# with the 0s written f_loor 0.0, called from libs/Blocks/demos/assemble.xtl
#   as bk:r_ead ("recipes.xtln", "tiny"):
# error[io]: recipes.xtln: .../libs/Blocks/src/recipes.xtln: No such file
```

The first is the documented rule (the type must be fixed where the
program is compiled), with a literal `0` the thing that leaves it open;
an example that is a value of fixed type would read more naturally.
The second disagrees with the reference ("A relative file is found
beside the program"): it is found beside the file the call is written
in. Asked: a relative path found beside the program that runs (or the
rule stated as it is, so a library documents it). Workaround: the
library does no I/O; it exports the read's example (`bk:s_chema 0`) and
a converter (`bk:f_rom`), and the program reads at its top level.

### M23: the same bits on every target (not yet taken)

Found by Saga 12 step lab-adapt (2026-12-26). The Model Lab's page runs
adapt.xtl's fits in chunks; a native test runs the same chunks and
gets every line of `xetal run adapt.xtl` exactly, but in Chromium the
fits that train all the parameters at a high rate end elsewhere (task
B's share 0.84 against 0.38). The cause is below the language: Rust's
`f64::exp`, `ln` and `tanh` are the platform's libm natively and Rust's
port of musl's libm in WebAssembly, and the two round some results
differently in the last bit. A minimal check, outside X_eTaL:

```
// a hash of x.exp() (and x.abs().ln(), x.tanh(), x.sqrt()) over
// 200000 values of x in -13 .. 14.4, built natively and for
// wasm32-unknown-unknown (run in node):
// exp DIFFERENT, ln DIFFERENT, tanh DIFFERENT, sqrt same
```

`s_qrt` agrees because both round it correctly. Native platforms
differ too: on a Linux host (glibc) LoRA's `qlora` and `sizes`
baselines and the Activations `g_elu` example, recorded on another
machine, differ from the command line's output in their last digits. Asked: the float
built-ins from one implementation on every target (the `libm` crate,
pure Rust, which X_eTaL already uses for `e_rf` in WebAssembly), so a
seeded program gives the same bits in a page as on the command line.
Workaround: none in X_eTaL; the pages' tests check parity natively.
Results are kept from turning on a last bit: on 2026-12-29 the nightly
on macOS failed on the Model Lab's adapt.xtl (its baseline recorded on
Linux), whose fits at a rate of 0.03 were chaotic (a start moved by one
part in 10^13 moved task B's share from 0.47 to 0.72); they now run at
0.01, where a start moved by one part in 10^9 either way gives the same
tables, and a page test checks that. sweep.xtl printed a run's floats
to the last digit, which differed in the 16th; it prints them to 10
places now.

### To take to X_eTaL

M22 (filed 2026-12-22) and M23 (filed 2026-12-26) wait to be added to X_eTaL's ledger; every
other ask here is in it (M21 since 2026-12-08, landed in its step 272
with the parser fix and D243, not the reflow-only patch proposed
above). A new ask goes here first as its
`docs/asks.toml` entry, ready to add there (this repository does not
change X_eTaL), and is marked not yet taken until the ledger has it.

### M5, M10

M5 is recorded with its repro in
`../X_eTaL-demos/docs/xetal-asks.md`; X_eTaL plans it with its host
bindings (Saga 23). M10 is declined: `e_ach` stays scalar-only, and
`m_ap` returns each result boxed; whether a mix turns those boxes back
into an array is for the user to decide in X_eTaL. With it the ten
digits of cnn-digits would be one `m_ap` giving a 10 x 10 matrix of
probabilities; today they are one `e_ach` per number wanted.

## Asks for X_eTaL-libraries

What the demos need from the libraries pinned by
`XETAL_LIBRARIES_COMMIT` is in
[`xetal-libraries-asks.md`](xetal-libraries-asks.md) (E1 to E3 from
the diffusion sampler, E4 to E9 for the Activations library: Trig,
Special, Equations' functions and differentiation); M19 above is what
those need from X_eTaL itself.
