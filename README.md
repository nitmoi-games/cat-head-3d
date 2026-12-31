# Cat Head 3D

A real cat's head in 3D, drawn live in the browser with WebGL2. There are no runtime dependencies.

**[Live demo](https://nitmoi-games.github.io/cat-head-3d/)**

![The 3D cat](docs/screenshot.jpg)

## Controls

| Action | Mouse / touch | Keyboard |
| --- | --- | --- |
| Turn | Drag | Arrow keys |
| Zoom | Scroll or pinch | `+` / `-` |
| Blink | Click or tap | Space or Enter |

The cat also blinks, looks around and moves its ears on its own. If your system asks for reduced motion, it stays still until you tap it.

Phones draw half the hairs at a lower resolution. Add `?lite=0` or `?lite=1` to the URL to turn this off or on.

## Run it locally

The page loads `cat.bin`, so it needs a local web server:

```bash
python3 -m http.server 8000 --directory public
```

Then open http://localhost:8000.

## Deploy

Every push to `main` publishes the `public/` folder to GitHub Pages (`.github/workflows/pages.yml`). There is no build step, so any other static host works too. `wrangler.jsonc` is set up for Cloudflare Workers static assets:

```bash
npx wrangler deploy
```

## Files

- `public/index.html`: the whole viewer (shaders, animation and controls)
- `public/cat.bin`: the cat data loaded by the viewer
- `src/`: the Python scripts that made `cat.bin`

The scripts in `src/` are here for reference. They need the original photos and working files, which are private, so `cat.bin` cannot be rebuilt from this repository alone.

## License

- **Code:** [MIT](LICENSE), Copyright (c) 2026 Nitmoi games
- **Cat data:** not covered by the MIT License, all rights reserved. See [LICENSE-CAT-DATA.md](LICENSE-CAT-DATA.md).

## Credits

Inspired by [Nobody](https://lab.edizegemercan.com/posts/nobody/) by Ediz Ege Mercan ([source](https://github.com/EddizEge/nobody), MIT License).
