"""Insert (or refresh) the "pull-off under interface strain" panel in crystal_builder_showcase.html.

Reads strained_slab_properties.py outputs (strained_*.json, one per slab and strain set) from the run dirs
given on the command line, takes each state's per-site removal energies, and reports them against the
same slab unstrained. The panel goes at the end of the "Taking one molecule off the surface" section,
between the STRAINED-PULLOFF markers, so running this again replaces it.

    python reports/builders/crystal_builder_showcase/add_strained_pulloff.py \
        reports/crystal_builder_showcase.html <dir with antcen_uma_tight/ and mleica_uma_tight/> [--tag preliminary]
"""
import argparse
import json
import re
import sys
from pathlib import Path

# (crystal dir, json stem, face label, reference json stem for the unstrained slab, strain-state labels)
RUNS = [
    ("antcen_uma_tight", "strained_110_rec", "ANTCEN", "(1 1 0)", "strained_110_rec",
     {"shared": "Recommended pair, shared", "full": "Recommended pair, all on this side"}),
    ("antcen_uma_tight", "strained_110_biax", "ANTCEN", "(1 1 0)", "strained_110_rec",
     {"biaxial_+2%": "+2 % biaxial", "biaxial_-2%": "−2 % biaxial"}),
    ("antcen_uma_tight", "strained_20m1_hi", "ANTCEN", "(2 0 −1)", "strained_20m1_hi",
     {"shared": "High-strain pair, shared", "full": "High-strain pair, all on this side"}),
    ("mleica_uma_tight", "strained_100t2_rec", "MLEICA", "(1 0 0) T2", "strained_100t2_rec",
     {"shared": "Recommended pair, shared", "full": "Recommended pair, all on this side"}),
    ("mleica_uma_tight", "strained_100t2_hi", "MLEICA", "(1 0 0) T2", "strained_100t2_rec",
     {"shared_20m1": "High-strain pair, shared", "full_20m1": "High-strain pair, all on this side"}),
    ("mleica_uma_tight", "strained_100t2_biax", "MLEICA", "(1 0 0) T2", "strained_100t2_rec",
     {"biaxial_+2%": "+2 % biaxial", "biaxial_-2%": "−2 % biaxial"}),
]
START, END = "<!-- STRAINED-PULLOFF:start -->", "<!-- STRAINED-PULLOFF:end -->"


def collect(root, suffix=""):
    rows, refs = [], {}
    for sub, stem, code, face, ref_stem, labels in RUNS:
        p = root / sub / f"{stem}{suffix}.json"
        rp = root / sub / f"{ref_stem}{suffix}.json"
        if not p.exists() or not rp.exists():
            continue
        ref = json.loads(rp.read_text())["states"]["none"]
        if not ref.get("removal"):
            continue
        refs[(code, face)] = {"ad": [r["adiabatic_kJ_mol"] for r in ref["removal"]], "vert": [r["vertical_kJ_mol"] for r in ref["removal"]],
                              "fmax": ref.get("removal_fmax", 0.02)}
        states = json.loads(p.read_text())["states"]
        for name, label in labels.items():
            s = states.get(name)
            if not s or not s.get("removal"):
                continue
            rows.append({"code": code, "face": face, "state": label,
                         "principal": [round(100 * x, 2) for x in s["principal"]],
                         "ad": [round(r["adiabatic_kJ_mol"], 1) for r in s["removal"]],
                         "vert": [round(r["vertical_kJ_mol"], 1) for r in s["removal"]],
                         "fmax": s.get("removal_fmax", 0.02)})
    for r in rows:
        ref = refs[(r["code"], r["face"])]
        r["ad0"] = [round(x, 1) for x in ref["ad"]]
        r["vert0"] = [round(x, 1) for x in ref["vert"]]
        r["dad"] = [round(a - b, 1) for a, b in zip(r["ad"], ref["ad"])]
        r["dvert"] = [round(a - b, 1) for a, b in zip(r["vert"], ref["vert"])]
    return rows


PANEL = r"""
    <div class="panel" id="sp-panel" style="margin-top:16px">
      <div><h3>Pull-off under the interface's strain <span id="sp-tag" style="font-family:var(--font-mono);font-size:12px;color:var(--warn)"></span></h3>
        <p class="note">Building an interface stretches or compresses each slab in plane to make the two lattices fit (the mismatch strain in section 6). To see how much that artificial strain alone changes what we measure, the same surface molecules were pulled off a single slab held at that strain (strained_slab_properties.py, UMA-omc). Shift = strained − unstrained for the same site, so it is the error the strain would add to a pull-off energy measured at the interface. <i>Shared</i> splits the mismatch between the two crystals; <i>all on this side</i> is the worst case. Principal strains are the largest and smallest in-plane stretch.</p></div>
      <div class="legend"><span><i style="background:var(--ant)"></i>anthracene, adiabatic</span><span><i style="background:var(--mal)"></i>maleic anhydride, adiabatic</span><span><i style="background:transparent;border:1px solid var(--muted)"></i>vertical (nothing relaxes)</span></div>
      <svg id="sp-chart" width="100%" style="display:block" role="img" aria-label="Change in pull-off energy for each strained slab and site"></svg>
      <div class="table-wrap"><table id="sp-table"></table></div>
      <p class="note" id="sp-note"></p>
    </div>
    <script type="application/json" id="sp-data">__SPDATA__</script>
    <script>
    (function () {
      const D = JSON.parse(document.getElementById("sp-data").textContent);
      const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
      const sg = x => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(1);
      const NAME = { ANTCEN: "Anthracene", MLEICA: "Maleic anhydride" };
      function render() {
        const rows = D.rows, col = c => css(c === "ANTCEN" ? "--ant" : "--mal");
        document.getElementById("sp-tag").textContent = D.tag ? "· " + D.tag : "";
        const W = 640, left = 250, right = 20, rh = 22, top = 22, H = top + rows.length * rh + 26;
        const svg = document.getElementById("sp-chart"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        const all = rows.flatMap(r => [...r.dad, ...r.dvert]), m = Math.max(4, ...all.map(Math.abs)) * 1.1;
        const X = x => left + (W - left - right) * (x + m) / (2 * m);
        let g = "";
        const step = m > 12 ? 5 : 2;
        for (let t = -Math.floor(m / step) * step; t <= m; t += step)
          g += `<line x1="${X(t)}" x2="${X(t)}" y1="${top - 6}" y2="${H - 22}" stroke="${css(t === 0 ? "--ink" : "--line")}" ${t === 0 ? 'stroke-opacity="0.6"' : ""}/><text x="${X(t)}" y="${H - 8}" font-size="11" text-anchor="middle" fill="${css("--muted")}">${sg(t).replace("+0.0", "0").replace(/\.0$/, "")}</text>`;
        g += `<text x="${(left + W - right) / 2}" y="${top - 10}" font-size="11" text-anchor="middle" fill="${css("--muted")}">shift in pull-off energy, kJ/mol (strained − unstrained)</text>`;
        let prev = "";
        rows.forEach((r, i) => {
          const y = top + i * rh + rh / 2, key = r.code + r.face;
          if (key !== prev) { if (i) g += `<line x1="0" x2="${W}" y1="${y - rh / 2}" y2="${y - rh / 2}" stroke="${css("--line")}"/>`; prev = key; }
          g += `<text x="0" y="${y + 4}" font-size="11.5" fill="${css("--ink")}">${NAME[r.code].split(" ")[0]} ${r.face} · ${r.state.replace("Recommended pair", "Rec.").replace("High-strain pair", "High-str.").replace("all on this side", "all here")}</text>`;
          r.dvert.forEach((d, k) => g += `<circle cx="${X(d)}" cy="${y}" r="4.5" fill="none" stroke="${css("--muted")}" stroke-width="1.5"><title>site ${k + 1}, vertical: ${r.vert0[k]} → ${r.vert[k]} kJ/mol (${sg(d)})</title></circle>`);
          r.dad.forEach((d, k) => g += `<circle cx="${X(d)}" cy="${y}" r="5" fill="${col(r.code)}" stroke="${css("--panel")}" stroke-width="2"><title>site ${k + 1}, adiabatic: ${r.ad0[k]} → ${r.ad[k]} kJ/mol (${sg(d)})</title></circle>`);
        });
        svg.innerHTML = g;
        let h = `<thead><tr><th>Slab</th><th>Strain state</th><th class="num">Principal strains %</th><th class="num">Pull-off, adiabatic (kJ/mol)</th><th class="num">Shift</th><th class="num">Vertical shift</th><th class="num">Relaxed to</th></tr></thead><tbody>`;
        for (const r of rows) h += `<tr><td>${NAME[r.code]} ${r.face}</td><td>${r.state}</td><td class="num">${r.principal.map(x => sg(x).replace(/^\+/, "+")).join(", ")}</td><td class="num">${r.ad0.map(x => x.toFixed(1)).join(" / ")} → ${r.ad.map(x => x.toFixed(1)).join(" / ")}</td><td class="num">${r.dad.map(sg).join(" / ")}</td><td class="num">${r.dvert.map(sg).join(" / ")}</td><td class="num">${r.fmax} eV/Å</td></tr>`;
        document.getElementById("sp-table").innerHTML = h + "</tbody>";
        document.getElementById("sp-note").innerHTML = D.note;
      }
      render();
      matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
      new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    })();
    </script>
"""

NOTE_PRELIM = ("Each slab has two distinct exposed sites; both are shown (\" / \" in the table, two dots per row). "
               "<b>Preliminary:</b> these removal relaxations stopped at 0.02 eV/Å, four times looser than the amorphous pull-off runs, "
               "so shifts of 1–3 kJ/mol are within what the relaxation tolerance can move. A rerun at 0.005 eV/Å is queued. "
               "The large drop on anthracene (2 0 −1) under the high-strain pair is well outside that range; its vertical energy barely moves, "
               "so the change comes from how the strained surface relaxes once the molecule has left.")
NOTE_FINAL = ("Each slab has two distinct exposed sites; both are shown (\" / \" in the table, two dots per row). "
              "Slabs relaxed to 0.0005 eV/Å and removals to 0.005 eV/Å, the same removal tolerance as the amorphous pull-off runs. "
              "At the strains of a real interface the shift is at most 1.4 kJ/mol, and under 1 kJ/mol for the recommended pair. "
              "Only ±2 % biaxial strain on anthracene moves it further: +2 to +3 when stretched, −4 to −6 when compressed. "
              "These values replace a preliminary set relaxed to 0.02 eV/Å, whose larger shifts (up to −8 kJ/mol on anthracene (2 0 −1)) "
              "came from incomplete relaxation.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252, which lacks the minus sign
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("page")
    ap.add_argument("root", help="directory holding antcen_uma_tight/ and mleica_uma_tight/ with the strained_*.json")
    ap.add_argument("--suffix", default="", help="json name suffix, e.g. _pulloff for the tight rerun")
    ap.add_argument("--tag", default="preliminary")
    args = ap.parse_args()
    rows = collect(Path(args.root), args.suffix)
    if not rows:
        raise SystemExit("no strained-slab removal results found")
    data = {"rows": rows, "tag": args.tag, "note": NOTE_PRELIM if args.tag == "preliminary" else NOTE_FINAL}
    block = START + PANEL.replace("__SPDATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")) + END
    page = Path(args.page)
    h = page.read_text(encoding="utf-8")
    if START in h:
        h = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda m: block, h, flags=re.S)
    else:
        sec = h.index('<section class="stage" id="removal">')
        end = h.index("</section>", sec)
        h = h[:end] + block + "\n  " + h[end:]
    page.write_text(h, encoding="utf-8")
    print(f"{len(rows)} strained states written into {page}")
    for r in rows:
        print(f"  {r['code']} {r['face']:11s} {r['state']:36s} adiabatic shift {r['dad']}  vertical shift {r['dvert']}")


if __name__ == "__main__":
    main()
