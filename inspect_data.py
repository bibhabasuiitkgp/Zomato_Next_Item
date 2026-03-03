import csv

r = list(csv.DictReader(open("output/synthetic_data.csv", "r", encoding="utf-8")))
print(f"Rows: {len(r)}")
print(f"Columns: {list(r[0].keys())}")

# Sample data
for row in r[:3]:
    print(f"  items: {row['items']}  ->  next: {row['next_recommendation']}")

# Unique items  
unique_items = set()
for row in r:
    unique_items.update(row["items"].split(","))
    unique_items.add(row["next_recommendation"])
print(f"\nUnique items: {len(unique_items)}")

# Cities
cities = set(row["user_city"] for row in r)
print(f"Cities: {cities}")

# Cuisines
cuisines = set(row["cart_main_cuisine"] for row in r)
print(f"Cuisines: {cuisines}")

# Time of day
tods = {}
for row in r:
    t = row["time_of_day"]
    tods[t] = tods.get(t, 0) + 1
print(f"Time of day dist: {tods}")

# Cold users
cold = sum(1 for row in r if row["is_cold_user"] == "1")
print(f"Cold users: {cold}/{len(r)} ({cold/len(r)*100:.1f}%)")

# Veg users
veg = sum(1 for row in r if row["user_preference"] == "Veg")
print(f"Veg users: {veg}/{len(r)} ({veg/len(r)*100:.1f}%)")

# Cart size distribution
cart_sizes = {}
for row in r:
    cs = row["cart_size"]
    cart_sizes[cs] = cart_sizes.get(cs, 0) + 1
print(f"Cart sizes: {cart_sizes}")
