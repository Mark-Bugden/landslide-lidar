import manifest from 'virtual:manifest';
import { mount } from '@mark-bugden/demo-kit';
import '@mark-bugden/demo-kit/tokens.scoped.css';
import '@mark-bugden/demo-kit/frame.css';
import './demo.css';

// static.webp sits beside demo.js in the bundle; `npm run dev` serves it from the page's folder.
const base = import.meta.env.DEV ? document.baseURI : import.meta.url;

const frame = mount({
  el: document.querySelector(`[data-demo="${manifest.slug}"]`),
  manifest,
  status: 'Coming soon: this demo is a stub.',
});

const still = document.createElement('img');
Object.assign(still, {
  src: new URL('static.webp', base).href,
  alt: 'Hillshade of a 3 × 3 km square of 2 m LiDAR terrain, lit from the north-west: ridges, valleys and hummocky slopes, on one of the 20 map sheets held out from training. Chosen for illustration. DMR 5G © ČÚZK, CC BY 4.0.',
  width: 1200,
  height: 675,
});
frame.stage.append(still);
