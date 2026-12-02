from navsim.agents.reva.data.scoring.lqr_boundary_data import BoundaryDataset


class LastScene:
    def __init__(self, source):
        self.source = source
        self.allow_partial = getattr(source, "allow_partial", False)
        self.bank = source.bank
        self.meta = source.meta
        self.last = None
        self.value = None

    def __len__(self):
        return len(self.source)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["last"] = None
        d["value"] = None
        return d

    def __getitem__(self, i):
        if self.last != i:
            self.value = self.source[i]
            self.last = i
        return self.value


class JointBoundaryDataset(BoundaryDataset):
    def __init__(self, source, labels, split):
        super().__init__(LastScene(source), labels, split)

    def __getitem__(self, i):
        result = super().__getitem__(i)
        row, g = divmod(int(i), self.groups)
        original = self.source[row]
        result.update(
            reference=original["reference"][g], diagnostics=original["diagnostics"][g]
        )
        return result
