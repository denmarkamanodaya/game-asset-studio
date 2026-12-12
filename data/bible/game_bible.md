<!--
GAME BIBLE: the source of truth for lore, party, powers, items and art style.
Fill in or replace everything marked EXAMPLE. Keep the structure: each "### " entry becomes one searchable chunk
(retrieval-augmented generation). After editing, re-index from the UI ("Re-index bible") or POST /api/bible/reindex.
Add more files to data/bible/: every *.md file here is indexed.
-->
# Game bible: EXAMPLE "Shards of the Ember Crown"

## Art style rules
### Overall look
16-bit SNES-era JRPG pixel art, early Final Fantasy feel. Clean 1 px dark outlines, flat cel shading with at most
3 shades per material, no anti-aliasing, no gradients, no dithering on characters. Characters face forward or 3/4 view,
chibi proportions about 2.5 heads tall. Light comes from the top left.

### Palette
SNES 15-bit colour: 24 colours per battle character, 32 per boss, 16 per icon or field sprite. Party members each own one signature colour:
fire = crimson/orange, ice = pale cyan/white, earth = olive/brown, light = gold/cream, shadow = violet/charcoal.
Skin tones: 3 shades. Metals: steel uses 3 blue-greys, gold uses 3 warm yellows.

### Asset sizes
Base resolution 640x360 (shown x3 on 1080p screens). Battle characters 64x64, bosses 128x128, overworld/field
sprites 32x48, item and skill icons 32x32, map tiles 32x32 seamless, battle backdrops 640x360.

## World and lore
### The world of Valdris (EXAMPLE)
A continent of floating islands bound by ancient chain-bridges. The Ember Crown, a relic that kept the islands aloft,
shattered into five elemental shards. Islands are slowly sinking into the Mistsea. Technology is medieval with
clockwork magic; no guns, no modern clothing, no sci-fi.

### Factions (EXAMPLE)
The Ashen Order (fire priests, crimson robes), the Frostward (ice knights of the north), the Rootkin (forest people
in olive and brown), the Lumen Choir (light healers in gold and white), the Hollow Court (shadow nobles, villains).

## Party members
### Kael – fire mage (EXAMPLE)
Young mage of the Ashen Order. Crimson hooded robe with gold trim, carved wooden staff topped by an ember crystal,
brown boots, short spiky auburn hair. Power set: Fire. Role: damage dealer. Personality: reckless and loyal.

### Lyra – ice knight (EXAMPLE)
Frostward knight in silver-blue plate armour with a white cape, longsword and kite shield with a snowflake crest,
long platinum braid. Power set: Ice. Role: tank.

### Bram – earth ranger (EXAMPLE)
Rootkin archer in an olive hooded cloak and leather armour, longbow and quiver, freckled, red beard.
Power set: Earth. Role: ranged support.

### Sera – light healer (EXAMPLE)
Lumen Choir cleric in a white and gold robe, crescent-moon staff, golden halo-like circlet, dark skin, white hair.
Power set: Light. Role: healer.

## Power sets (combinable)
### Fire (EXAMPLE)
Skills: Ember (small damage), Flame Wall (row damage), Inferno (big damage). Status: Burn. Weak to Ice.
Combo with Earth = Magma (damage + slow). Combo with Light = Solar Flare (damage + blind).

### Ice (EXAMPLE)
Skills: Frost, Glacier Shield (defence up), Blizzard. Status: Freeze. Weak to Fire.
Combo with Light = Prism (reflect magic). Combo with Shadow = Black Ice (damage + silence).

### Earth (EXAMPLE)
Skills: Stone Shot, Thorn Snare (bind), Quake. Status: Bind. Weak to Ice.
Combo with Fire = Magma. Combo with Light = Bloom (heal over time).

### Light (EXAMPLE)
Skills: Mend (heal), Radiance (cure status), Holy (damage vs shadow). Status: Blind (on enemies).
Combo with Fire = Solar Flare. Combo with Ice = Prism. Combo with Earth = Bloom.

### Shadow (enemy only, EXAMPLE)
Skills: Drain, Curse, Void. Status: Curse. Weak to Light.

## Items
### Item types and stat ranges (EXAMPLE)
Types: weapon, armour, accessory, consumable, key item.
Stats (integers): attack 0–120, defence 0–100, magic 0–120, speed -10–30, hp_restore 0–999, mp_restore 0–200.
Rarity: common, uncommon, rare, legendary (legendary at most one stat above 100).
Elements: fire, ice, earth, light, shadow, none (must match a power set above).
Prices in gil: common 10–200, uncommon 200–1500, rare 1500–8000, legendary not for sale.

### Naming conventions (EXAMPLE)
Item names are 1–3 words, fantasy-medieval, no brand names or modern words. Fire items use words like ember, cinder,
ash; ice items frost, rime, glacier; earth items root, stone, thorn; light items dawn, halo, lumen; shadow items
hollow, gloom, void. Flavour text: one or two sentences, in-world voice, at most 160 characters.

### Example items (EXAMPLE)
Ember Staff – weapon, fire, uncommon, attack 18, magic 42. "Warm to the touch, even in the Frostward winter."
Rime Plate – armour, ice, rare, defence 64, speed -4. "Forged in glacier water by Frostward smiths."
Lumen Draught – consumable, light, common, hp_restore 250. "Tastes of honey and morning bells."

## Enemies
### Hollow Court enemies (EXAMPLE)
Shade soldiers in violet-black armour with glowing eyes, gloom bats, mist wraiths, clockwork golems corrupted by
shadow. Bosses are 48x48.
