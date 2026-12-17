"""Extract complete HTML tags without mistaking quoted '>' for a tag boundary."""

from html.parser import HTMLParser


class _TagParser(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.source = source
        self.offsets = [0]
        # HTMLParser counts lines using LF, including in CRLF input.
        for index, character in enumerate(source):
            if character == "\n":
                self.offsets.append(index + 1)
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(self.get_starttag_text())

    def handle_startendtag(self, tag, attrs):
        self.tags.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        line, column = self.getpos()
        start = self.offsets[line - 1] + column
        end = self.source.index(">", start) + 1
        self.tags.append(self.source[start:end])


def html_tag_sequence(source):
    """Keep exact tag spelling, attributes, whitespace and ordering; ignore prose."""
    parser = _TagParser(source)
    parser.feed(source)
    parser.close()
    return parser.tags
