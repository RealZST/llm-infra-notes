import re
#!/usr/bin/env python3
"""Render a bottleneck-chain note.

    python3 scripts/build-chain.py <slug> [zh|en ...]

Reads  _notes_src/<slug>/chain.<lang>.yml
Writes _notes_src/<slug>/post.<lang>.md   (then run scripts/build-note.sh <slug>)

A chain is a list of segments; each segment is a list of steps. A step names the
current bottleneck (one of three walls), the technique that relieves it, and the
wall the bottleneck moves to. The step that follows must start on that wall: the
script refuses to render a chain that breaks this.
"""
import pathlib
import sys

import yaml

SITE = pathlib.Path(__file__).resolve().parent.parent
WALLS = ("mem", "calc", "move")
TEXT = {
    "zh": {
        "short": {"mem": "显存", "calc": "算力", "move": "带宽"},
        "wall": {"mem": "显存墙", "calc": "算力墙", "move": "带宽墙"},
        "head": ("当前瓶颈", "做法", "瓶颈转移到"),
        "cost": "代价：{}。",
        "moves": "瓶颈转移到",
        "more": "详细推导：{} →",
        "dots": "……",
        "next": "接：{} →",
        "walls_toc": "三堵墙",
        "zh_only": "",
        "key": ("当前瓶颈", "瓶颈转移"),
        "note": "没有横向箭头的行，瓶颈仍在同一列。图中是一条典型路径，实际的瓶颈随模型、硬件和负载变化，每次转移的条件写在正文里。点击任意一行跳到说明。",
        "cards": (
            ("mem", "Data Placement", "显存开销", "数据放在哪、占多少显存", "显存墙", "Bytes", "H100：80 GB"),
            ("calc", "Data Calculation", "计算开销", "在数据上执行的浮点运算", "算力墙", "FLOP/s", "H100 BF16：989 TFLOP/s"),
            ("move", "Data Movement", "搬运开销", "访存（HBM 与 SRAM 之间）与通信（GPU 之间、节点之间）", "带宽墙", "Bytes/s",
             "H100：HBM 3.35 TB/s，NVLink 450 GB/s；跨节点网络 50 GB/s（每个 GPU 一块 400 Gb/s 网卡）"),
        ),
        "colon": "：",
    },
    "en": {
        "short": {"mem": "Memory", "calc": "Compute", "move": "Bandwidth"},
        "col": {"mem": "Mem", "calc": "Comp", "move": "BW"},
        "wall": {"mem": "Memory wall", "calc": "Compute wall", "move": "Bandwidth wall"},
        "head": ("Bottleneck", "Technique", "Bottleneck moves to"),
        "cost": " Cost: {}.",
        "moves": "Bottleneck moves to",
        "more": "Derivation: {} →",
        "dots": "…",
        "next": "Continues in: {} →",
        "walls_toc": "Three walls",
        "zh_only": " (in Chinese)",
        "key": ("Current bottleneck", "Bottleneck shift"),
        "note": "A row without a horizontal arrow keeps the bottleneck in the same column. The figure shows one typical path; the actual bottleneck depends on the model, the hardware and the load, and the text gives the condition for each move. Click a row to jump to its section.",
        "cards": (
            ("mem", "Data Placement", "Memory cost", "where data is stored and how much memory it takes", "Memory wall", "Bytes", "H100: 80 GB"),
            ("calc", "Data Calculation", "Compute cost", "the floating-point operations run on the data", "Compute wall", "FLOP/s", "H100 BF16: 989 TFLOP/s"),
            ("move", "Data Movement", "Movement cost", "memory access (between HBM and SRAM) and communication (between GPUs, between nodes)", "Bandwidth wall", "Bytes/s",
             "H100: HBM 3.35 TB/s, NVLink 450 GB/s; inter-node network 50 GB/s (one 400 Gb/s NIC per GPU)"),
        ),
        "colon": ": ",
    },
}


def tag(t, wall, link=None):
    label = t["wall"][wall] + (f" · {link}" if link else "")
    return f'<span class="bc-tag {wall}">{label}</span>'


def render(chain, lang, slug):
    t = TEXT[lang]
    fig, body, num, mod = [], [], 0, 0
    # map_only (the main line): the figure alone; each row opens the step in its chapter.
    map_only = chain.get("map_only", False)
    has_walls = any(s.get("wall") for seg in chain["segments"] for s in seg["steps"])
    head = ('<div class="bc-hd"><span class="bc-tk3">'
            + "".join(f'<b class="{w}">{t.get("col", t["short"])[w]}</b>' for w in WALLS)
            + "</span>" + "".join(f"<span>{h}</span>" for h in t["head"]) + "</div>")
    for seg in chain["segments"]:
        steps = seg["steps"]
        rows, secs = [], []
        for i, s in enumerate(steps):
            num += 1
            sid = s["id"]
            wall = s.get("wall")
            if not wall:  # plain section: background material that is not a link of the chain
                secs.append(f'<section class="bc-st plain" id="{sid}"><p class="bc-n"></p>'
                            f'<div class="bc-sl"><h3>{s["method"]}</h3></div>'
                            f'<div class="bc-sr">{s.get("why", "")}{s.get("detail", "")}</div></section>')
                num -= 1
                continue
            assert wall in WALLS, (sid, wall)
            nxt = next((x for x in steps[i + 1:] if x.get("wall")), None)
            to = s.get("to")
            if nxt is None:
                # The last step may still name where the bottleneck goes, when the
                # segment says which note continues from there (seg["next"]).
                assert to is None or seg.get("next"), f"{sid}: the last step has a 'to' but the segment has no 'next'"
                nxt = {"link": s.get("to_link")}
            else:
                assert to == nxt["wall"], f"{sid}: moves to {to}, but {nxt['id']} starts on {nxt['wall']}"
            if to:
                assert to in WALLS and s.get("to_why") and (map_only or s.get("after")), f"{sid}: needs to_why and after"
            prev_in = any(x.get("wall") for x in steps[:i])
            m = s.get("module")
            if m:  # a module groups the steps up to the next module; its chapter derives them in full
                mod += 1
                line = f'<b class="{wall}"></b>' if prev_in else ""
                href = s["goto"].split("#")[0] if map_only else f"#m{mod}"
                # In the contents of the main line: the module, under its segment (unless they share a name).
                toc = f' data-toc="3" data-toc-text="{m["title"]}"' if m["title"] != seg.get("title") else ""
                anchor = f' id="m{mod}"{toc}' if map_only else ""
                # The main line is chapter 0 and the background chapter 1, so module k is chapter k + 1.
                label = (f"第 {mod + 1} 章" if lang == "zh" else f"Ch. {mod + 1}") if map_only else mod
                rows.append(f'<a class="bc-r g at-{wall} to-{wall}"{anchor} href="{href}"><span class="bc-tk">{line}</span>'
                            f'<span class="bc-g"><u>{label}</u><b>{m["title"]}</b><em>{m["sum"]}</em></span></a>')
                link = ""
                if s.get("more"):
                    has_lang = (SITE / "_notes_src" / s["more"]["slug"] / f"post.{lang}.md").exists()
                    suffix = "" if lang == "en" and has_lang else "zh/"
                    label = t["more"].format(s["more"]["title"] + ("" if has_lang else t["zh_only"]))
                    link = f'<a href="/notes/{s["more"]["slug"]}/{suffix}">{label}</a>'
                if not map_only:
                    secs.append(f'<div class="bc-mh" id="m{mod}"><u>{mod}</u><h3>{m["title"]}</h3><span>{m["sum"]}</span>{link}</div>')
            in_module = mod > 0
            track = "<i></i>"
            land = ""
            if to:
                if to != wall:
                    side = "rt" if WALLS.index(to) > WALLS.index(wall) else "lf"
                    track += f'<em class="{to}"></em><s class="{side}"></s>'
                track += f'<b class="{to}"></b>'
                land = f'<span class="bc-t {to}"><b>{t["short"][to]}</b>{s["to_why"]}</span>'
            target = f'id="{sid}" href="{s["goto"]}"' if map_only else f'href="#{sid}"'
            rows.append(f'<a class="bc-r at-{wall} to-{to or wall}{" in" if prev_in else ""}" {target}>'
                        f'<span class="bc-tk">{track}</span><span class="bc-p"><u>{num}</u>{s["problem"]}</span>'
                        f'<span class="bc-m">{s["method"]}</span>{land}</a>')
            if map_only:
                continue
            techs = "".join(
                f'<li><b>{x["name"]}</b>{x["how"]}'
                + (f'<span class="bc-cost">{t["cost"].format(x["cost"])}</span>' if x.get("cost") else "")
                # A branch: another answer to the same bottleneck, with its own move.
                + (f'<span class="bc-alt">{t["moves"]}{tag(t, x["to"], x.get("to_link"))}{x.get("to_why", "")}</span>' if x.get("to") else "")
                + "</li>"
                for x in s.get("techs", []))
            techs = f'<ul class="bc-techs">{techs}</ul>' if techs else ""
            moves = (f'<p class="bc-nx"><span class="bc-ar">{t["moves"]}</span>{tag(t, to, nxt.get("link"))}{s["after"]}</p>'
                     if to else "")
            more = ""
            if s.get("more") and not in_module:
                # A chapter without an English version is linked in Chinese.
                has_lang = (SITE / "_notes_src" / s["more"]["slug"] / f"post.{lang}.md").exists()
                suffix = "" if lang == "en" and has_lang else "zh/"
                label = t["more"].format(s["more"]["title"] + ("" if has_lang else t["zh_only"]))
                more = f'<p class="bc-more"><a href="/notes/{s["more"]["slug"]}/{suffix}">{label}</a></p>'
            why = f'<p>{s["why"]}</p>' if s.get("why") else ""
            secs.append(f'<section class="bc-st" id="{sid}"><p class="bc-n">{num}</p>'
                        f'<div class="bc-sl"><h3>{s["method"]}</h3><p class="bc-lim">{tag(t, wall, s.get("link"))}{s["problem"]}</p></div>'
                        f'<div class="bc-sr">{why}{techs}{s.get("detail", "")}{moves}{more}</div></section>')
        if rows:
            last = next(x for x in reversed(steps) if x.get("wall"))
            nx = seg.get("next")
            if nx:
                href = f'/notes/{nx["slug"]}/{"zh/" if lang == "zh" else ""}' + (f'#{nx["id"]}' if nx.get("id") else "")
                at = last.get("to") or last["wall"]
                out_cls = "" if nx["slug"] == slug else " out"   # into another chapter
                rows.append(f'<a class="bc-r nx{out_cls} at-{at}" href="{href}"><span class="bc-tk"><i></i></span>'
                            f'<span class="bc-p">{t["next"].format(nx["title"])}</span></a>')
                # Into another chapter: the figure keeps the row; below the text the page's
                # chapter navigation leads there, so the text does not repeat the link.
                end = (f'<p class="bc-dots"><a href="{href}">{t["next"].format(nx["title"])}</a></p>'
                       if nx["slug"] == slug else "")
            else:
                rows.append(f'<div class="bc-r e at-{last["wall"]}"><span class="bc-tk"><i></i></span><span class="bc-p">{t["dots"]}</span></div>')
                end = f'<p class="bc-dots">{t["dots"]}</p>'
            at = max(i for i, x in enumerate(steps) if x.get("wall"))   # steps before it are all rendered
            secs.append(end) if mod else secs.insert(sum(1 for _ in steps[:at + 1]), end)
            title = (f'<div class="bc-sh"><b>{seg["title"]}</b><span>{seg.get("goal", "")}</span></div>' if seg.get("title") else "")
            seg_id = (f' id="{seg["id"]}" data-toc="2" data-toc-text="{seg["title"]}"'
                      if map_only and seg.get("id") else "")
            fig.append(f'<div class="bc-seg"{seg_id}>{title}{head}{"".join(rows)}</div>')
        if seg.get("title") and not map_only:
            body.append(f'<h2 id="{seg["id"]}">{seg["title"]}</h2>'
                        + (f'<p class="bc-goal">{seg["goal"]}</p>' if seg.get("goal") else ""))
        body.append("".join(secs))
    out = ['<div class="bc" markdown="0">']
    out += [f'<span id="{a}"></span>' for a in chain.get("aliases", [])]
    out.append(f'<p class="bc-lead">{chain["lead"]}</p>')
    if chain.get("walls"):
        toc = f' data-toc="2" data-toc-text="{t["walls_toc"]}"' if map_only else ""
        out.append(f'<div class="bc-walls" id="costs"{toc}>' + "".join(
            f'<div class="{w}"><b class="en">{en}</b><p><strong>{name}</strong>{t["colon"]}{what}</p>'
            f'<span class="w">{wall} · <code>{unit}</code></span><em>{hw}</em></div>'
            for w, en, name, what, wall, unit, hw in t["cards"]) + "</div>")
    if chain.get("intro"):
        out.append(f'<p class="bc-intro">{chain["intro"]}</p>')
    if has_walls:
        k = t["key"]
        # The legend comes before the figure, so the marks are known when the reader reaches it.
        bulb = ('<svg class="bc-bulb" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 18h6M10 21h4'
                'M8.5 14.5a6 6 0 1 1 7 0c-.6.5-1 1.2-1 2V17h-5v-.5c0-.8-.4-1.5-1-2z"/></svg>')
        out.append(f'<div class="bc-tip">{bulb}<div><p class="bc-key"><span><i class="k1"></i>{k[0]}</span>'
                   f'<span><i class="k1"></i><i class="k2"></i><i class="k3"></i>{k[1]}</span></p>'
                   f'<p class="bc-kn">{chain.get("note", t["note"])}</p></div></div>')
        out.append(f'<div class="bc-map">{"".join(fig)}</div>')
    if not map_only:
        out.append(f'<div class="bc-bd">{"".join(body)}</div>')
    out.append("</div>")
    html = "\n".join(out)
    assert "{{" not in html and "{%" not in html, "Liquid delimiters in the chain"
    tail = chain.get("tail", "").strip()
    return cite(html) + "\n\n" + (number_refs(tail) + "\n" if tail else "")


def cite(html):
    """[@3] or [@3,5] in the text becomes superscript links to the reference list."""
    def sup(m):
        links = ", ".join(f'<a href="#ref-{n}">{n}</a>' for n in re.findall(r"\d+", m.group(1)))
        return f'<sup class="cite">[{links}]</sup>'
    return re.sub(r"\s*\[@([\d,\s]+)\]", sup, html)


def number_refs(tail):
    """Give each entry of the reference list the id its citations point to."""
    count = iter(range(1, 10**6))
    return re.sub(r"<li>", lambda m: f'<li id="ref-{next(count)}">', tail)


def main():
    slug = sys.argv[1]
    src = SITE / "_notes_src" / slug
    langs = sys.argv[2:] or [p.suffixes[0][1:] for p in sorted(src.glob("chain.*.yml"))]
    for lang in langs:
        chain = yaml.safe_load((src / f"chain.{lang}.yml").read_text())
        (src / f"post.{lang}.md").write_text(render(chain, lang, slug))
        print("wrote", src / f"post.{lang}.md")


if __name__ == "__main__":
    main()
