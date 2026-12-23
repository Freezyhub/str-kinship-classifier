"""The project card: one builder, two outputs.

The card is the first thing on the project page and it is also a standalone
file for the portfolio, at docs/card/index.html. Those are the same card, so
they are built from here rather than maintained twice - scripts/make_card.py
regenerates the file, and a test fails if it has drifted from this module.

On the project page the card goes in through components.html, which gives it
its own frame, rather than st.html. Both of st.html's filters catch this
card: it strips every SVG element, so a sprite with <use> - and an inline
<svg> too - arrives as six empty chips, and it drops a <style> block that
carries data URIs, which takes the whole design with it. A frame has neither
limit, and it also stops the card's CSS reaching Streamlit's own furniture.

The marks are therefore CSS background images rather than markup: the card
is one <style> plus plain divs, which is what let it survive being moved
between the two contexts while the rest was being worked out.

Everything is still scoped under .pcard. The selectors are ordinary words -
.card, .flow, .stage, .name - and the standalone file has no frame to
protect it.
"""

import base64

MARKS = {
    "pandas":
        '<rect x="9" y="6" width="6" height="15" rx="1.4" fill="#150458"/> <rect x="9" y="26" width="6" height="16" rx="1.4" fill="#150458"/> <rect x="21" y="6" width="6" height="36" rx="1.4" fill="#E70488"/> <rect x="33" y="6" width="6" height="16" rx="1.4" fill="#150458"/> <rect x="33" y="27" width="6" height="15" rx="1.4" fill="#150458"/>',
    "python":
        '<path fill="#3776AB" d="M23.6 4c-4.3 0-8 .6-8 4.6v4.1h8.3v1.2H11.9c-3.3 0-6.1 2-7 5.8-1 4.4-1 7.1 0 11.7.8 3.4 2.7 5.8 6 5.8h3.3v-5.5c0-3.7 3.2-7 7-7h8.2c3.1 0 5.6-2.6 5.6-5.7V8.6c0-3-2.6-5.3-5.6-5.8C27.5 4.3 25.5 4 23.6 4zm-4.5 3.2c.9 0 1.6.7 1.6 1.6s-.7 1.6-1.6 1.6-1.6-.7-1.6-1.6.7-1.6 1.6-1.6z"/> <path fill="#FFD43B" d="M24.4 44c4.3 0 8-.6 8-4.6v-4.1h-8.3v-1.2h11.9c3.3 0 6.1-2 7-5.8 1-4.4 1-7.1 0-11.7-.8-3.4-2.7-5.8-6-5.8h-3.3v5.5c0 3.7-3.2 7-7 7h-8.2c-3.1 0-5.6 2.6-5.6 5.7v10.4c0 3 2.6 5.3 5.6 5.8 2.4.4 4.4.7 6.3.7zm4.5-3.2c-.9 0-1.6-.7-1.6-1.6s.7-1.6 1.6-1.6 1.6.7 1.6 1.6-.7 1.6-1.6 1.6z"/>',
    "xgboost":
        '<g fill="none" stroke="#C7221F" stroke-width="2.6" stroke-linecap="round"> <path d="M24 12v7M24 19l-9 7M24 19l9 7"/> <path d="M15 30v4M15 34l-4 5M15 34l4 5"/> <path d="M33 30v4M33 34l-4 5M33 34l4 5"/> </g> <g fill="#C7221F"> <circle cx="24" cy="10" r="3"/> <circle cx="15" cy="28" r="2.5"/> <circle cx="33" cy="28" r="2.5"/> </g>',
    "shap":
        '<rect x="4" y="13" width="19" height="9" rx="2" fill="#008BFB"/> <rect x="25" y="13" width="19" height="9" rx="2" fill="#FF0051"/> <rect x="11" y="26" width="12" height="9" rx="2" fill="#008BFB"/> <rect x="25" y="26" width="9" height="9" rx="2" fill="#FF0051"/> <rect x="23" y="8" width="2" height="32" rx="1" fill="#6b7280"/>',
    "huggingface":
        '<circle cx="24" cy="24" r="16" fill="#FFD21E"/> <g fill="#32343D"> <circle cx="18" cy="21" r="2.4"/> <circle cx="30" cy="21" r="2.4"/> <path d="M16 28c0 4 3.6 7 8 7s8-3 8-7c0-1-1-1.5-1.8-1-1.7 1-3.9 1.5-6.2 1.5s-4.5-.5-6.2-1.5c-.8-.5-1.8 0-1.8 1z"/> </g> <g fill="#FF9D0B"> <path d="M9 24.5c-1.8-.6-3.4.8-3 2.6.3 1.6 1.6 3.4 3.2 4.6z"/> <path d="M39 24.5c1.8-.6 3.4.8 3 2.6-.3 1.6-1.6 3.4-3.2 4.6z"/> </g>',
    "streamlit":
        '<path fill="#FF4B4B" d="M3 16.5 23.4 7.4a1.4 1.4 0 0 1 1.2 0L45 16.5 24.6 26.2a1.4 1.4 0 0 1-1.2 0z"/> <path fill="#FFA0A0" d="M3 16.5 24 26.6V42z"/> <path fill="#D92D2D" d="M45 16.5 24 26.6V42z"/>',
}

_CSS_TEMPLATE = """
  /* ---------------------------------------------------------------- tokens */
  .pcard {
    --ink:      #191919;
    --soft:     #6b7280;
    --line:     #e4e7eb;
    --panel:    #ffffff;
    --accent:   #257de0;   /* categorical slot 1 */
    --accent2:  #f47230;   /* categorical slot 2 */
    --warm1:    #fdf0e3;
    --warm2:    #fbe3cd;
    --stage:  .62s;        /* one stage's entrance */
    --gap:    .18s;        /* delay between stages */
    --loop:   4.2s;        /* the idle cycle, long enough not to nag */
  }

  .pcard, .pcard * { box-sizing: border-box; }


  /* ------------------------------------------------------------------ card */
  .pcard .card {
    width: min(1120px, 100%);
    background: var(--panel);
    border-radius: 26px;
    padding: 44px 48px 40px;
    box-shadow: 0 1px 2px rgba(16,24,40,.04),
                0 24px 60px -18px rgba(16,24,40,.18);
  }

  .pcard .eyebrow {
    font-size: 13px; font-weight: 600; letter-spacing: .09em;
    text-transform: uppercase; color: var(--accent); margin: 0 0 14px;
  }

  .pcard h1 {
    margin: 0 0 14px;
    font-size: clamp(30px, 4.2vw, 46px);
    line-height: 1.08;
    letter-spacing: -.022em;
    font-weight: 800;
  }

  .pcard .lede { margin: 0 0 30px; max-width: 70ch; font-size: 17px;
          line-height: 1.55; color: #3f4650; }
  .pcard .lede b { color: var(--ink); font-weight: 650; }

  /* ----------------------------------------------------------- the pipeline */
  .pcard .flow {
    position: relative;
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 10px;
    padding: 30px 8px 26px;
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
    margin-bottom: 28px;
  }

  /* The line the stages sit on. It draws itself left to right, and the
     stages land behind it as it passes. */
  .pcard .rail {
    position: absolute; left: 8px; right: 8px; top: 74px; height: 2px;
    background: var(--line); overflow: hidden;
  }
  .pcard .rail::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    transform-origin: left center;
    transform: scaleX(0);
    animation: draw 2.4s cubic-bezier(.22,.61,.36,1) .15s forwards;
  }
  @keyframes draw { to { transform: scaleX(1); } }

  /* A light runs the rail on a loop once it is drawn, so the pipeline
     reads as carrying something rather than as a finished diagram. */
  .pcard .rail::before {
    content: ""; position: absolute; top: 0; bottom: 0; width: 120px;
    background: linear-gradient(90deg, transparent,
                                rgba(255,255,255,.95), transparent);
    animation: run var(--loop) linear 2.6s infinite;
  }
  @keyframes run {
    from { transform: translateX(-140px); }
    to   { transform: translateX(calc(100% + 1120px)); }
  }

  .pcard .stage {
    position: relative;
    display: flex; flex-direction: column; align-items: center;
    text-align: center;
    opacity: 0;
    transform: translateY(14px);
    animation: rise var(--stage) cubic-bezier(.22,.61,.36,1) forwards;
  }
  @keyframes rise { to { opacity: 1; transform: none; } }

  /* Stagger: stage n starts as the rail reaches it.

     The index is an inline --i on each stage rather than a run of
     nth-child rules. The rail is itself a child of .flow, so nth-child was
     counting it and every delay sat one place out - which put the last
     stage on no delay at all and animated it first. An explicit index
     cannot drift when a sibling is added. */
  .pcard .stage { animation-delay: calc(var(--i) * var(--gap) + .2s); }

  .pcard .chip {
    width: 76px; height: 76px; border-radius: 20px;
    background: #fff; border: 1px solid var(--line);
    display: grid; place-items: center;
    box-shadow: 0 2px 10px rgba(16,24,40,.06);
  }
  /* A soft pulse once the chip has landed - a single beat, not a loop. */
  /* Two animations, in order: one beat as the chip lands, then a float
     that never stops. The float's delay puts its start after the beat, and
     its own stagger keeps the six out of phase, so the row reads as a wave
     travelling the pipeline rather than six things bobbing in unison. */
  .pcard .stage .chip {
    animation: beat .5s ease-out both,
               float var(--loop) ease-in-out infinite;
    animation-delay: calc(var(--i) * var(--gap) + .5s),
                     calc(var(--i) * .42s + 1.1s);
  }
  @keyframes float {
    0%, 100% { transform: translateY(0)     rotate(0deg); }
    30%      { transform: translateY(-5px)  rotate(-.9deg); }
    65%      { transform: translateY(2.5px) rotate(.7deg); }
  }

  /* The mark inside breathes a little against its chip, which keeps the
     logo itself alive rather than riding along as cargo. */
  .pcard .mk {
    animation: breathe var(--loop) ease-in-out infinite;
    animation-delay: calc(var(--i) * .42s + 1.3s);
  }
  @keyframes breathe {
    0%, 100% { transform: scale(1); }
    42%      { transform: scale(1.085); }
  }
  @keyframes beat {
    0%   { box-shadow: 0 2px 10px rgba(16,24,40,.06); }
    45%  { box-shadow: 0 2px 10px rgba(16,24,40,.06),
                       0 0 0 7px rgba(37,125,224,.13); }
    100% { box-shadow: 0 2px 10px rgba(16,24,40,.06),
                       0 0 0 0 rgba(37,125,224,0); }
  }

  /* Each mark is a background image, not an <svg> element: Streamlit's
     st.html strips SVG out of the markup entirely, so a sprite - or even an
     inline <svg> - arrives on the project page as an empty chip. CSS
     survives, so the marks travel as data URIs in these rules and the same
     module serves both places. */
  .pcard .mk { width: 42px; height: 42px; display: block;
               background: center / contain no-repeat; }
{{MARK_RULES}}

  .pcard .name { margin-top: 12px; font-size: 14px; font-weight: 650; }
  .pcard .role { margin-top: 3px; font-size: 12px; line-height: 1.35;
          color: var(--soft); max-width: 15ch; }

  /* -------------------------------------------------------------- the facts */
  .pcard .facts { display: flex; flex-wrap: wrap; gap: 30px 44px; }
  .pcard .fact { opacity: 0; transform: translateY(10px);
          animation: rise .5s ease-out forwards; }
  .pcard .fact:nth-of-type(1) { animation-delay: 1.5s; }
  .pcard .fact:nth-of-type(2) { animation-delay: 1.62s; }
  .pcard .fact:nth-of-type(3) { animation-delay: 1.74s; }
  .pcard .fact:nth-of-type(4) { animation-delay: 1.86s; }
  .pcard .fact b { display: block; font-size: 27px; font-weight: 800;
            letter-spacing: -.02em; color: var(--accent); }
  .pcard .fact span { font-size: 13px; color: var(--soft); }

  .pcard .foot { margin: 26px 0 0; padding-top: 18px;
          border-top: 1px solid var(--line);
          font-size: 12.5px; color: var(--soft); line-height: 1.5; }


  /* Reduced motion: the finished card, perfectly still. The loops are the
     part that matters here - an entrance someone missed is harmless, but a
     logo that never stops moving is exactly what this setting is for. */
  @media (prefers-reduced-motion: reduce) {
    .pcard .stage, .pcard .fact { opacity: 1; transform: none;
                                  animation: none; }
    .pcard .rail::after  { transform: scaleX(1); animation: none; }
    .pcard .rail::before { display: none; }
    .pcard .stage .chip, .pcard .mk { animation: none; transform: none; }
  }

  @media (max-width: 760px) {
    .pcard .card { padding: 30px 24px 28px; border-radius: 20px; }
    .pcard .flow  { grid-template-columns: repeat(3, 1fr); row-gap: 26px; }
    .pcard .rail  { display: none; }
  }
"""


def _data_uri(svg):
    """An SVG as a base64 data URI.

    Base64 rather than percent-encoding: the marks carry #hex colours and
    quotes, and one missed escape is a silently blank chip.
    """
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return 'url("data:image/svg+xml;base64,' + encoded + '")'


def _mark_rules():
    """One background rule per mark."""
    rules = []
    for name, inner in MARKS.items():
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" '
               'viewBox="0 0 48 48">' + inner + '</svg>')
        rules.append("  .pcard .mk-" + name + " { background-image: "
                     + _data_uri(svg) + "; }")
    return "\n".join(rules)


CSS = _CSS_TEMPLATE.replace("{{MARK_RULES}}", _mark_rules())

CARD = """<main class="card" id="card">

  <p class="eyebrow">Forensic genomics &middot; Explainable ML</p>

  <h1>STR kinship classification<br>with SciBERT report drafting</h1>

  <p class="lede">
    Given the 24-locus STR profiles of two people, decide how they are
    related: <b>parent-child</b>, <b>full siblings</b>, <b>half siblings</b>,
    <b>avuncular</b> or <b>unrelated</b>. Compute the per-locus likelihood
    index behind that decision, and draft the conclusion. Eight architectures were compared on one shared feature set;
    the result is checked against the classical likelihood ratio rather than
    offered in place of it.
  </p>

  <!-- One logo per stage: the row is the architecture, not a badge wall. -->
  <section class="flow" aria-label="Pipeline and the tools at each stage">
    <div class="rail" aria-hidden="true"></div>

    <div class="stage" style="--i:0">
      <div class="chip"><i class="mk mk-pandas"></i></div>
      <div class="name">pandas</div>
      <div class="role">1,600 profiles, 800 pairs</div>
    </div>

    <div class="stage" style="--i:1">
      <div class="chip"><i class="mk mk-python"></i></div>
      <div class="name">Python</div>
      <div class="role">17 engineered features</div>
    </div>

    <div class="stage" style="--i:2">
      <div class="chip"><i class="mk mk-xgboost"></i></div>
      <div class="name">XGBoost</div>
      <div class="role">best of eight models</div>
    </div>

    <div class="stage" style="--i:3">
      <div class="chip"><i class="mk mk-shap"></i></div>
      <div class="name">SHAP</div>
      <div class="role">per-prediction attribution</div>
    </div>

    <div class="stage" style="--i:4">
      <div class="chip"><i class="mk mk-huggingface"></i></div>
      <div class="name">SciBERT</div>
      <div class="role">conclusion selection</div>
    </div>

    <div class="stage" style="--i:5">
      <div class="chip"><i class="mk mk-streamlit"></i></div>
      <div class="name">Streamlit</div>
      <div class="role">the testing interface</div>
    </div>
  </section>

  <section class="facts" aria-label="Headline figures">
    <div class="fact"><b>98.75%</b><span>Best test accuracy</span></div>
    <div class="fact"><b>8</b><span>Architectures compared</span></div>
    <div class="fact"><b>24</b><span>Autosomal STR loci</span></div>
    <div class="fact"><b>93.0%</b><span>SciBERT report accuracy</span></div>
  </section>

  <p class="foot">
    Scikit-learn carries the pedigree-level GroupKFold split and the grid
    searches; LightGBM, TabNet and a GATv2 graph model are among the eight
    compared. Simulated training data: methods demonstration only, not
    validated for forensic casework.
  </p>

</main>"""


def markup():
    """Styles and body in one string, for embedding in a page."""
    return "<style>" + CSS + "</style><div class=\"pcard\">" + CARD + "</div>"


#: The frame's height on the project page, in pixels, and the reason it is
#: a constant rather than measured.
#:
#: The card's height depends on the width of Streamlit's column: 743px once
#: the column is 820px or wider, but 850 at 700px, 934 at 600, and 1120 by
#: the time the column is 420. Measured in a browser, not estimated.
#:
#: A static components.html frame cannot resize itself. The obvious trick -
#: have the card postMessage streamlit:setFrameHeight, the way Streamlit's
#: own component library does - was tried and is ignored for static
#: components, so it is not here pretending to work.
#:
#: So: sized for the wide case, where almost everyone will see it, and the
#: frame is allowed to scroll rather than clip. That way round because the
#: last line of the card is the disclaimer, and a frame that silently cuts
#: "not validated for forensic casework" off the bottom on a narrow screen
#: is the one failure this card must not have.
EMBED_HEIGHT = 780

PAGE_CHROME = """
  body { margin: 0; background: transparent;
         font-family: 'Inter', 'Source Sans Pro', 'Segoe UI', system-ui,
                      sans-serif; }
  .pcard { width: 100%; }
"""


def document(standalone=True):
    """The card as a complete HTML document.

    standalone=True is the portfolio file: a warm page background, centred,
    with a replay key. False is the version for the frame on the project
    page: transparent, flush to the edges and without the replay key, so it
    sits in the page as a block rather than as a page within a page.
    """
    if standalone:
        chrome = """
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
         padding: 48px 24px;
         background: linear-gradient(135deg, #fdf0e3 0%, #ffffff 55%,
                                     #fbe3cd 100%);
         font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
  .pcard { width: min(1120px, 100%); }
  .replay { position: fixed; right: 18px; bottom: 16px; font-size: 12px;
            color: #6b7280; background: rgba(255,255,255,.8);
            border: 1px solid #e4e7eb; border-radius: 8px; padding: 5px 10px; }
  @media (prefers-reduced-motion: reduce) { .replay { display: none; } }
"""
        extra = '<p class="replay">Press <b>R</b> to replay</p>'
        script = """
<script>
  // Replay by re-inserting the card, which restarts every CSS animation.
  addEventListener('keydown', function (event) {
    if (event.key !== 'r' && event.key !== 'R') return;
    var card = document.querySelector('.pcard');
    var fresh = card.cloneNode(true);
    card.parentNode.replaceChild(fresh, card);
  });
</script>"""
    else:
        chrome, extra, script = PAGE_CHROME, "", ""

    return ("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>STR kinship classification - project card</title>
<style>""" + chrome + """</style>
</head>
<body>
""" + markup() + """
""" + extra + script + """
</body>
</html>
""")
