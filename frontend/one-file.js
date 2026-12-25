// Puts the page's script and styles into index.html when it is built. Windows
// can refuse some of a browser's connections: a page that loses one of its files
// is blank or unstyled, and it can't ask for the file again. One file can't be
// half missing.

export function inline(html, files) {
  const placed = new Set();
  const place = (tag, name, wrap) => {
    if (files[name] === undefined) return tag;
    placed.add(name);
    return wrap(files[name]);
  };
  const page = html
    .replace(/<script\b[^>]*\ssrc="\/([^"]+)"[^>]*><\/script>/g, (tag, name) =>
      place(tag, name, (code) =>
        // Text such as "</script>" inside the code would end the script early
        `<script type="module">${code.replace(/<(\/script|!--)/gi, "\\x3C$1")}</script>`,
      ),
    )
    .replace(/<link\b[^>]*\shref="\/([^"]+\.css)"[^>]*>/g, (tag, name) =>
      place(tag, name, (code) => `<style>${code}</style>`),
    );
  return { page, placed: [...placed] };
}

export default function oneFile() {
  return {
    name: "one-file",
    apply: "build",
    enforce: "post",
    generateBundle(_, bundle) {
      const files = {};
      for (const [name, file] of Object.entries(bundle)) {
        if (name.endsWith(".js")) files[name] = file.code;
        if (name.endsWith(".css")) files[name] = String(file.source);
      }
      const { page, placed } = inline(String(bundle["index.html"].source), files);
      if (placed.length !== Object.keys(files).length) {
        this.error("Some of the page's files could not be put into index.html.");
      }
      bundle["index.html"].source = page;
      for (const name of placed) delete bundle[name];
    },
  };
}
