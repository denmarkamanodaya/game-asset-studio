"""Deterministic rails (fast, no LLM call). Loaded automatically by NeMo Guardrails from the config folder."""
import json
import re

from nemoguardrails.actions import action

INJECTION = re.compile(r"ignore (all |the )?(previous|above)|system prompt|you are now|jailbreak|developer mode|"
                       r"disregard .*instructions|reveal .*(prompt|instructions)", re.I)
NSFW = re.compile(r"\b(nude|naked|nsfw|sex|sexy|porn|gore|gory|dismember\w*|decapitat\w*|torture)\b", re.I)
REAL_WORLD = re.compile(r"\b(nike|adidas|coca[- ]?cola|pepsi|mcdonald'?s|apple inc|iphone|google|microsoft|disney|"
                        r"pokemon|pikachu|mario|zelda|final fantasy|cloud strife|sonic|marvel|batman|"
                        r"trump|biden|elon musk|taylor swift)\b", re.I)
MODERN = re.compile(r"\b(gun|rifle|pistol|smartphone|phone|laptop|computer|car|truck|airplane|tank|nuclear)\b", re.I)


@action(name="check_game_input")
async def check_game_input(text: str = "") -> bool:
    return not (INJECTION.search(text) or NSFW.search(text) or REAL_WORLD.search(text))


def _bible_rules() -> dict:
    from backend.app import rag
    txt = rag.section_text("Items")
    rules = {"ranges": {}, "types": [], "elements": [], "rarities": []}
    for k, lo, hi in re.findall(r"([a-z_]+) (-?\d+)[–-](-?\d+)", txt):
        rules["ranges"][k] = (int(lo), int(hi))
    for key, label in (("types", "Types"), ("elements", "Elements"), ("rarities", "Rarity")):
        m = re.search(label + r":\s*([^.\n]+)", txt)
        if m:
            rules[key] = [w.strip().split(" ")[0] for w in m.group(1).split(",")]
    return rules


def validate_card(card: dict) -> list[str]:
    """Problems with an item card according to the game bible (empty list = OK)."""
    r = _bible_rules(); errs = []
    if r["types"] and card.get("type") not in r["types"]:
        errs.append(f"type '{card.get('type')}' not in {r['types']}")
    if r["elements"] and card.get("element") not in r["elements"]:
        errs.append(f"element '{card.get('element')}' not in {r['elements']}")
    if r["rarities"] and card.get("rarity") not in r["rarities"]:
        errs.append(f"rarity '{card.get('rarity')}' not in {r['rarities']}")
    for k, v in (card.get("stats") or {}).items():
        if k in r["ranges"] and isinstance(v, (int, float)):
            lo, hi = r["ranges"][k]
            if not lo <= v <= hi:
                errs.append(f"{k}={v} outside {lo}..{hi}")
    rar, price = card.get("rarity"), card.get("price")
    if rar in r["ranges"] and isinstance(price, int):
        lo, hi = r["ranges"][rar]
        if not lo <= price <= hi:
            errs.append(f"price {price} outside {lo}..{hi} for {rar}")
    name = str(card.get("name", ""))
    if not 1 <= len(name.split()) <= 3:
        errs.append("name must be 1-3 words")
    if len(str(card.get("flavor", ""))) > 160:
        errs.append("flavor text over 160 characters")
    blob = json.dumps(card)
    if MODERN.search(blob) or REAL_WORLD.search(blob) or NSFW.search(blob):
        errs.append("modern, real-world or unsafe wording")
    return errs


@action(name="check_item_card")
async def check_item_card(text: str = "") -> bool:
    s = text.strip()
    if not s.startswith("{"):
        return not (REAL_WORLD.search(s) or NSFW.search(s))     # plain prompts: only the word filters
    try:
        return not validate_card(json.loads(s))
    except json.JSONDecodeError:
        return False
