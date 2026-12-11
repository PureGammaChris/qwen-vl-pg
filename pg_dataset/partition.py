"""Deterministic, lineage-aware group partitioning with stratum balancing."""

import hashlib
from collections import Counter, defaultdict

SPLITS = ("train", "dev", "test")
DEFAULT_WEIGHTS = (70, 15, 15)


class DisjointSets:
    def __init__(self, keys):
        self.parents = {key: key for key in keys}

    def find(self, key):
        root = key
        while self.parents[root] != root:
            root = self.parents[root]
        while key != root:
            nxt = self.parents[key]
            self.parents[key] = root
            key = nxt
        return root

    def merge(self, lhs, rhs):
        a, b = sorted((self.find(lhs), self.find(rhs)))
        self.parents[b] = a


class _HammingIndex:
    """BK tree over integer fingerprints. Store one representative per hash."""

    def __init__(self):
        self.root = None

    def insert(self, fingerprint, group):
        if self.root is None:
            self.root = (fingerprint, group, {})
            return
        node = self.root
        while True:
            distance = (fingerprint ^ node[0]).bit_count()
            if distance == 0:
                return
            if distance not in node[2]:
                node[2][distance] = (fingerprint, group, {})
                return
            node = node[2][distance]

    def within(self, fingerprint, radius):
        stack = [self.root] if self.root is not None else []
        while stack:
            reference, group, children = stack.pop()
            distance = (fingerprint ^ reference).bit_count()
            if distance <= radius:
                yield group
            stack.extend(child for edge, child in children.items() if distance - radius <= edge <= distance + radius)


def _seeded(seed, subject):
    return hashlib.sha256(f"{seed}\0{subject}".encode()).hexdigest()


def partition(records, fingerprints, *, seed, weights, near_duplicate_distance):
    groups = defaultdict(list)
    for row in records:
        groups[row["group"]].append(row)
    sets, links = DisjointSets(groups), Counter()
    by_lineage = {}
    for group, members in sorted(groups.items()):
        strata = {(row["family"], row["difficulty"]) for row in members}
        if len(strata) != 1:
            raise ValueError(f"{group}: members must share family and difficulty")
        for key in sorted({key for row in members for key in row["leakage_keys"]}):
            other = by_lineage.setdefault(key, group)
            if sets.find(other) != sets.find(group):
                sets.merge(other, group)
                links["lineage_merges"] += 1

    if near_duplicate_distance is not None:
        index = _HammingIndex()
        for row in sorted(records, key=lambda item: item["id"]):
            if row["id"] not in fingerprints:
                continue
            group, fingerprint = row["group"], fingerprints[row["id"]]
            for other in index.within(fingerprint, near_duplicate_distance):
                if sets.find(other) != sets.find(group):
                    sets.merge(other, group)
                    links["image_similarity_merges"] += 1
            index.insert(fingerprint, group)

    components = defaultdict(set)
    for group in groups:
        components[sets.find(group)].add(group)
    strata_by_component = {}
    fixed = {}
    for component, group_ids in sorted(components.items()):
        rows = [row for group in sorted(group_ids) for row in groups[group]]
        strata_by_component[component] = Counter((row["family"], row["difficulty"]) for row in rows)
        explicit = {row["split"] for row in rows if row["split"] is not None}
        if len(explicit) > 1:
            raise ValueError(f"{component}: linked groups have conflicting explicit splits")
        if explicit:
            fixed[component] = explicit.pop()

    total = Counter((row["family"], row["difficulty"]) for row in records)
    weight_total = sum(weights)
    targets = {
        split: {stratum: amount * weight for stratum, amount in total.items()}
        for split, weight in zip(SPLITS, weights)
    }
    allocated = {split: Counter() for split in SPLITS}
    assigned = dict(fixed)
    for component, split in sorted(fixed.items()):
        allocated[split].update(strata_by_component[component])

    def objective(split, counts):
        # Incremental squared target deviation in each touched stratum. Include
        # total-volume balance so many tiny strata cannot starve one split.
        previous = allocated[split]
        delta = 0.0
        for stratum, volume in counts.items():
            residual = previous[stratum] * weight_total - targets[split][stratum]
            increment = volume * weight_total
            delta += (2 * residual * increment + increment**2) / (total[stratum] * weight_total**2)
        residual = sum(previous.values()) * weight_total - sum(targets[split].values())
        increment = sum(counts.values()) * weight_total
        return delta + (2 * residual * increment + increment**2) / (len(records) * weight_total**2)

    pending = sorted(
        set(components) - set(fixed),
        key=lambda key: (-sum(strata_by_component[key].values()), _seeded(seed, key), key),
    )
    for component in pending:
        counts = strata_by_component[component]
        split = min(SPLITS, key=lambda name: (objective(name, counts), _seeded(seed, f"{component}/{name}"), name))
        assigned[component] = split
        allocated[split].update(counts)

    split_by_group = {group: assigned[sets.find(group)] for group in sorted(groups)}
    report = {
        "groups": len(groups), "components": len(components), "explicit_components": len(fixed),
        "links": {key: links[key] for key in ("lineage_merges", "image_similarity_merges")},
        "splits": {},
        "component_membership": {key: sorted(values) for key, values in sorted(components.items())},
    }
    for split in SPLITS:
        split_groups = {group for group, value in split_by_group.items() if value == split}
        report["splits"][split] = {
            "groups": len(split_groups), "rows": sum(allocated[split].values()),
            "strata": [
                {"family": family, "difficulty": difficulty, "rows": count}
                for (family, difficulty), count in sorted(allocated[split].items())
            ],
        }
    return split_by_group, report
