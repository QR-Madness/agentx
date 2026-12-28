/**
 * The controls of a memory settings page, each bound to its key: the value comes from the
 * page's draft, and the bounds, the help and the shipped default from the manifest.
 *
 * Not a hook: a control can sit in a part of the page that is shown only sometimes.
 */

import type { ReactNode } from 'react';
import { ModelPickerField } from '../common/ModelPickerField';
import { NumberField, SettingsSection, SliderField, TemperatureField, TextField, ToggleField } from '../settings/fields';
import { bindSetting, type SettingsManifestValue } from '../unified-settings/SettingsManifestContext';

const percent = (value: number) => `${(value * 100).toFixed(0)}%`;

export function memoryFields<T extends object>(
  settings: T,
  update: (patch: Partial<T>) => void,
  manifest: SettingsManifestValue | null,
) {
  type Key = Extract<keyof T, string>;
  const set = (key: Key, value: unknown) => update({ [key]: value } as Partial<T>);
  const bind = (key: Key) => {
    const binding = bindSetting(manifest, 'memory', key, settings[key]);
    // An empty name of a model says what "inherit" says, so it is no change.
    if (binding?.defaultValue === 'inherit' && settings[key] === '') binding.isModified = false;
    return { binding, onReset: binding ? () => set(key, binding.defaultValue) : undefined };
  };
  /** The settings that have a control on the page, in the order the controls are made. */
  const shown: Key[] = [];
  const control = (key: Key) => {
    shown.push(key);
    return bind(key);
  };
  /** The draft's value; the shipped default only while a server doesn't send the key. */
  const value = <V,>(key: Key, shipped: V): V =>
    (settings[key] ?? bind(key).binding?.defaultValue ?? shipped) as V;

  return {
    value,
    /** Write the shipped default into each of these. */
    reset: (keys: readonly Key[]) =>
      update(Object.fromEntries(keys.map(key => [key, bind(key).binding?.defaultValue ?? ''])) as Partial<T>),
    /**
     * The folded block. What is folded away must not hide that it was changed, so the title
     * says how many settings differ from their shipped default. It counts those that have a
     * control in the block, and no other.
     */
    advanced: (parts: () => ReactNode) => {
      const before = shown.length;
      const content = parts();
      const changed = shown.slice(before).filter(key => bind(key).binding?.isModified).length;
      return (
        <SettingsSection title={changed ? `Advanced · ${changed} changed` : 'Advanced'} variant="disclosure">
          {content}
        </SettingsSection>
      );
    },
    toggle: (key: Key, label: string, hint?: ReactNode) => (
      <ToggleField key={key} label={label} hint={hint} checked={value(key, false)} onChange={v => set(key, v)} {...control(key)} />
    ),
    /** `empty` is what an emptied field, or a zero, becomes. */
    number: (key: Key, label: string, empty: number, hint?: ReactNode) => (
      <NumberField key={key} label={label} hint={hint} value={value(key, empty)} fallback={empty} onChange={v => set(key, v)} {...control(key)} />
    ),
    share: (key: Key, label: string, { min = 0, max = 1, step = 0.05 } = {}, hint?: ReactNode) => (
      <SliderField
        key={key} label={label} hint={hint} value={value(key, max)} min={min} max={max} step={step} format={percent}
        onChange={v => set(key, v)} {...control(key)}
      />
    ),
    text: (key: Key, label: string, placeholder: string) => (
      <TextField key={key} label={label} placeholder={placeholder} value={value(key, '')} onChange={v => set(key, v)} {...control(key)} />
    ),
    /** `none` is what the picker says while the setting names no model ("inherit" is no name). */
    model: (key: Key, label: string, none = 'Inherited') => (
      <ModelPickerField
        key={key} label={label} placeholder={none} value={value(key, '').replace(/^inherit$/, '')}
        onChange={v => set(key, v)} showDefault={false} {...control(key)}
      />
    ),
    /** `model` is the setting that names the model: some take no temperature. */
    temperature: (key: Key, model: Key) => (
      <TemperatureField key={key} model={value(model, '')} value={value(key, 0.2)} min={0} max={1} step={0.05} onChange={v => set(key, v)} {...control(key)} />
    ),
  };
}

/** A named part inside a settings section. */
export function SettingsPart({ title, hint, children }: { title: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="settings-part">
      <h4 className="settings-part-title">{title}</h4>
      {hint && <p className="settings-description">{hint}</p>}
      <div className="settings-grid">{children}</div>
    </div>
  );
}
