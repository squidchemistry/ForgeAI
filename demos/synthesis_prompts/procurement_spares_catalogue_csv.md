Output: demos/procurement/docs/spares_catalogue.csv

---

Write a CSV spares catalogue for the fleet of a fictional ship manager, "Kestrel Ship Management". Output only the CSV.

Columns: part_number,part_name,category,vessel_system,unit,unit_price_usd,stock_qty,lead_time_days,supplier_code

- About 32 rows covering main engine, auxiliary engine, pumps, valves, electrical, deck and safety spares.
- part_number format KSM-<area>-<4 digits>, e.g. KSM-ME-1001 (ME main engine, AE auxiliary engine, PU pumps, VA valves, EL electrical, DK deck, SF safety).
- Realistic USD prices with two decimals, from about 25 to 6,500. Stock quantities from 1 to 300 (expensive parts should have low stock). Lead times of 5 to 45 days.
- supplier_code is either HMS (Harbourline Marine Supplies: main engine, starting system, electrical, safety) or BES (Bosun Engineering Spares: pumps, valves, filters, seals and gaskets, deck).
- No commas inside fields.
