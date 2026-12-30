"""Extract the published HTML code listing for inspection, not execution."""
from html.parser import HTMLParser
from pathlib import Path


class Listing(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.skip = 0
        self.lines = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        classes = dict(attrs).get("class", "").split()
        if "ltx_listingline" in classes:
            self.depth = 1
            self.parts = []
        elif self.depth:
            self.depth += 1
            if "ltx_tag_listingline" in classes:
                self.skip = self.depth

    def handle_endtag(self, tag):
        if self.depth:
            if self.skip == self.depth:
                self.skip = 0
            self.depth -= 1
            if not self.depth:
                self.lines.append("".join(self.parts))

    def handle_data(self, data):
        if self.depth >= 2 and not self.skip:
            self.parts.append(data)


if __name__ == "__main__":
    root = Path(__file__).parent / "upstream"
    parser = Listing()
    parser.feed((root / "intra_expert_2605.08575v1.html").read_text())
    output = root / "intra_expert_appendix_B.txt"
    output.write_text("\n".join(parser.lines) + "\n")
    print(f"Extracted {len(parser.lines)} listing lines to {output}")
