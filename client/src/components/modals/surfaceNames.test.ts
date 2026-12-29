/** Whoever hears the interface is told what has opened: every surface is a dialog with a name. */

import { describe, expect, it } from 'vitest';
import portal from './ModalPortal.tsx?raw';
import settings from '../unified-settings/UnifiedSettings.tsx?raw';
import tools from '../toolkit/ToolkitPage.tsx?raw';
import profiles from '../unified-profile-editor/UnifiedProfileEditor.tsx?raw';

describe('the names of what opens', () => {
  it.each([
    ['Settings', settings],
    ['Connectors & Tools', tools],
    ['Agent Profiles', profiles],
  ])('%s says it itself', (name, source) => {
    expect(source).toMatch(new RegExp(`role="dialog"\\s+aria-modal="true"\\s+aria-label="${name}"`));
  });

  it('a drawer or a dialog has its name in the portal', () => {
    const between = (from: string, to: string) => portal.slice(portal.indexOf(from), portal.indexOf(to, portal.indexOf(from)));
    const keys = (block: string) => [...block.matchAll(/^ {2}'?([A-Za-z]+)'?(?::|,$)/gm)].map((found) => found[1]);
    const fullScreen = keys(between('const FULLSCREEN_SURFACES', ']);'));
    const shells = keys(between('const MODAL_REGISTRY', '\n};')).filter((component) => !fullScreen.includes(component));
    expect(shells.length).toBeGreaterThan(8);
    expect(keys(between('const NAMES', '\n};')).sort()).toEqual(shells.sort());
  });
});
