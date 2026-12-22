import { makeElement } from "../astro/AstroDom";

/** What the corner menu's items do. Each is supplied by the page, so this
 * file only draws the corner and handles its keys. */
export interface CornerMenuActions {
  openSettings: () => void;
  openModelsPage: () => void;
  askGroundControl: () => void;
  openCommunity: () => void;
  reportProblem: () => void;
  openHelp: () => void;
}

/** One menu item: its words, its glyph and, for Settings, the shortcut the
 * menu bar also offers. */
interface CornerMenuItem {
  label: string;
  testID: string;
  glyphPath: string;
  shortcut?: string;
  act: (actions: CornerMenuActions) => void;
}

/** Drawn inline like the skills' glyphs: the page may load images only from
 * its own bundle, and an inline path follows the text colour around it. */
const GLYPH_PATHS = {
  settings: "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM19.4 13a7.6 7.6 0 0 0 0-2l2-1.6-2-3.4-2.4 1a7.4 7.4 0 0 0-1.7-1L15 3.5h-4l-.4 2.5a7.4 7.4 0 0 0-1.7 1l-2.4-1-2 3.4L6.6 11a7.6 7.6 0 0 0 0 2l-2 1.6 2 3.4 2.4-1a7.4 7.4 0 0 0 1.7 1l.4 2.5h4l.4-2.5a7.4 7.4 0 0 0 1.7-1l2.4 1 2-3.4z",
  models: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5",
  groundControl: "M4 5h16v10H9l-5 4zM9 9h6M9 12h4",
  community: "M8 9h.01M16 9h.01M5 18l1.5-3A8 6.5 0 1 1 12 18.5c-1.4 0-2.8-.3-4-.8z",
  report: "M4 5h16v11H9l-5 4zM12 8v4M12 15h.01",
  help: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .8-1 1.5v.4M12 17h.01",
  chevron: "M7 14l5-5 5 5",
} as const;

/** The items above the line lead into the app; those below lead to help:
 * first the helper on this Mac, then people, then the website. */
const MENU_GROUPS: ReadonlyArray<ReadonlyArray<CornerMenuItem>> = [
  [
    { label: "Settings", testID: "corner-menu-settings", glyphPath: GLYPH_PATHS.settings, shortcut: "⌘,", act: (actions) => actions.openSettings() },
    { label: "Get more models", testID: "corner-menu-models", glyphPath: GLYPH_PATHS.models, act: (actions) => actions.openModelsPage() },
  ],
  [
    { label: "Chat for setup help", testID: "corner-menu-ground-control", glyphPath: GLYPH_PATHS.groundControl, act: (actions) => actions.askGroundControl() },
    { label: "Join the community", testID: "corner-menu-community", glyphPath: GLYPH_PATHS.community, act: (actions) => actions.openCommunity() },
    { label: "Report a problem", testID: "corner-menu-report", glyphPath: GLYPH_PATHS.report, act: (actions) => actions.reportProblem() },
    { label: "Help on the web", testID: "corner-menu-help", glyphPath: GLYPH_PATHS.help, act: (actions) => actions.openHelp() },
  ],
];

/** What the row says when the person has not given a name. */
const UNNAMED_LABEL = "Settings and help";

function makeGlyph(document: Document, className: string, glyphPath: string): SVGSVGElement {
  const glyph = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  glyph.setAttribute("class", className);
  glyph.setAttribute("viewBox", "0 0 24 24");
  glyph.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", glyphPath);
  glyph.append(path);
  return glyph;
}

/** The first letter of a name, as one whole character, so a name that
 * starts with an accented letter or an emoji is never cut in half. */
export function nameInitial(nickname: string): string {
  const firstCharacter = Array.from(nickname.trim())[0];
  return firstCharacter === undefined ? "" : firstCharacter.toLocaleUpperCase();
}

/**
 * The sidebar's bottom-left corner: the person's name, or "Settings and
 * help" before they give one, and a small menu that opens upward from it.
 *
 * People look in this corner for settings in other chat apps, and the app
 * has no account, so the corner holds the one thing it knows about the
 * person (the name from Settings) and the ways out to the app's settings,
 * its models, the community and help.
 */
export class SidebarCornerMenu {
  public readonly element: HTMLElement;
  private readonly document: Document;
  private readonly actions: CornerMenuActions;
  private readonly row: HTMLButtonElement;
  private readonly badge: HTMLElement;
  private readonly label: HTMLElement;
  private readonly menu: HTMLElement;
  private readonly menuItems: HTMLButtonElement[] = [];
  private readonly closeOnOutsidePress = (pointerEvent: Event): void => {
    if (!this.element.contains(pointerEvent.target as Node)) {
      this.close(false);
    }
  };

  public constructor(init: { document: Document; actions: CornerMenuActions }) {
    this.document = init.document;
    this.actions = init.actions;
    this.element = makeElement(this.document, "div", "sidebar-corner");
    this.menu = this.buildMenu();
    this.badge = makeElement(this.document, "span", "sidebar-corner__badge");
    this.badge.setAttribute("aria-hidden", "true");
    this.label = makeElement(this.document, "span", "sidebar-corner__label");
    this.row = makeElement(this.document, "button", "sidebar-corner__row");
    this.row.type = "button";
    this.row.dataset.testid = "sidebar-corner";
    this.row.setAttribute("aria-haspopup", "menu");
    this.row.setAttribute("aria-expanded", "false");
    this.row.append(this.badge, this.label, makeGlyph(this.document, "sidebar-corner__chevron", GLYPH_PATHS.chevron));
    this.row.addEventListener("click", () => (this.isOpen ? this.close(true) : this.open()));
    this.element.append(this.menu, this.row);
    this.element.addEventListener("keydown", (keyEvent) => this.handleKey(keyEvent));
    this.showName("");
  }

  public get isOpen(): boolean {
    return !this.menu.hidden;
  }

  /** Shows the person's name with its first letter in the badge, or a gear
   * and "Settings and help" when there is no name. */
  public showName(nickname: string): void {
    const initial = nameInitial(nickname);
    this.label.textContent = initial === "" ? UNNAMED_LABEL : nickname.trim();
    this.row.setAttribute("aria-label", initial === "" ? UNNAMED_LABEL : `${nickname.trim()}: settings and help`);
    this.badge.classList.toggle("sidebar-corner__badge--named", initial !== "");
    this.badge.replaceChildren(initial === "" ? makeGlyph(this.document, "sidebar-corner__badge-glyph", GLYPH_PATHS.settings) : initial);
  }

  private buildMenu(): HTMLElement {
    const menu = makeElement(this.document, "div", "sidebar-corner__menu");
    menu.setAttribute("role", "menu");
    menu.dataset.testid = "sidebar-corner-menu";
    menu.hidden = true;
    MENU_GROUPS.forEach((menuGroup, groupIndex) => {
      if (groupIndex > 0) {
        const separator = makeElement(this.document, "div", "sidebar-corner__separator");
        separator.setAttribute("role", "separator");
        menu.append(separator);
      }
      for (const menuItem of menuGroup) {
        menu.append(this.buildItem(menuItem));
      }
    });
    return menu;
  }

  private buildItem(menuItem: CornerMenuItem): HTMLButtonElement {
    const itemButton = makeElement(this.document, "button", "sidebar-corner__item");
    itemButton.type = "button";
    itemButton.setAttribute("role", "menuitem");
    itemButton.tabIndex = -1;
    itemButton.dataset.testid = menuItem.testID;
    itemButton.append(makeGlyph(this.document, "sidebar-corner__item-glyph", menuItem.glyphPath), makeElement(this.document, "span", "sidebar-corner__item-label", menuItem.label));
    if (menuItem.shortcut !== undefined) {
      itemButton.append(makeElement(this.document, "span", "sidebar-corner__shortcut", menuItem.shortcut));
    }
    itemButton.addEventListener("click", () => {
      this.close(false);
      menuItem.act(this.actions);
    });
    this.menuItems.push(itemButton);
    return itemButton;
  }

  private open(): void {
    this.menu.hidden = false;
    this.row.setAttribute("aria-expanded", "true");
    this.row.classList.add("sidebar-corner__row--open");
    this.document.addEventListener("pointerdown", this.closeOnOutsidePress, true);
    this.menuItems[0]?.focus();
  }

  /** Closes the menu; `returnsFocus` puts the keyboard back on the row, as
   * Escape does, while a press elsewhere leaves focus where it went. */
  private close(returnsFocus: boolean): void {
    this.menu.hidden = true;
    this.row.setAttribute("aria-expanded", "false");
    this.row.classList.remove("sidebar-corner__row--open");
    this.document.removeEventListener("pointerdown", this.closeOnOutsidePress, true);
    if (returnsFocus) {
      this.row.focus();
    }
  }

  /** Escape closes; the arrow keys, Home and End move between items and
   * wrap around; Tab closes, so focus never stays inside a hidden menu. */
  private handleKey(keyEvent: KeyboardEvent): void {
    if (!this.isOpen) {
      return;
    }
    if (keyEvent.key === "Escape") {
      keyEvent.preventDefault();
      this.close(true);
      return;
    }
    if (keyEvent.key === "Tab") {
      this.close(false);
      return;
    }
    const focusedIndex = this.menuItems.indexOf(this.document.activeElement as HTMLButtonElement);
    const nextIndex = nextItemIndex(keyEvent.key, focusedIndex, this.menuItems.length);
    if (nextIndex !== null) {
      keyEvent.preventDefault();
      this.menuItems[nextIndex]?.focus();
    }
  }
}

/** Where a key moves focus in a menu of `itemCount` items, or null for a key
 * that does not move it. From outside the menu (-1), Down goes to the first
 * item and Up to the last. */
export function nextItemIndex(key: string, focusedIndex: number, itemCount: number): number | null {
  if (itemCount === 0) {
    return null;
  }
  switch (key) {
    case "ArrowDown":
      return focusedIndex < 0 ? 0 : (focusedIndex + 1) % itemCount;
    case "ArrowUp":
      return focusedIndex < 0 ? itemCount - 1 : (focusedIndex - 1 + itemCount) % itemCount;
    case "Home":
      return 0;
    case "End":
      return itemCount - 1;
    default:
      return null;
  }
}
