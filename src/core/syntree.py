class SynTreeNode:
    def __init__(self, value):
        self.value = value
        self.leaves = []

    def parse(self, line):
        """Parse a syntactic tree from a string representation."""
        pairs = line
        structure = None
        if "#" in line:
            pairs, structure = line.split("#", 1)
            
        self.leaves = [tuple(p) for p in pairs.split("/")]
        if structure:
            self._build_tree(structure.strip())
        
    def __repr__(self, level=0):
        ret = "\t" * level + repr(self.value) + "\n"
        for child in self.children:
            ret += child.__repr__(level + 1)
        return ret