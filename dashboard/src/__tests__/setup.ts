import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";

const DEFAULT_WIDTH = 800;
const DEFAULT_HEIGHT = 240;

class ResizeObserverPolyfill {
  private readonly callback: ResizeObserverCallback;

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback;
  }

  observe(target: Element): void {
    const rect = target.getBoundingClientRect();
    const width = rect.width || DEFAULT_WIDTH;
    const height = rect.height || DEFAULT_HEIGHT;
    const entry = {
      target,
      contentRect: {
        width,
        height,
        top: 0,
        left: 0,
        bottom: height,
        right: width,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      },
      borderBoxSize: [{ inlineSize: width, blockSize: height }],
      contentBoxSize: [{ inlineSize: width, blockSize: height }],
      devicePixelContentBoxSize: [{ inlineSize: width, blockSize: height }],
    } as unknown as ResizeObserverEntry;

    this.callback([entry], this as unknown as ResizeObserver);
  }

  unobserve(_target: Element): void {
    // No-op in jsdom
  }

  disconnect(): void {
    // No-op in jsdom
  }
}

globalThis.ResizeObserver = ResizeObserverPolyfill as unknown as typeof ResizeObserver;

if (typeof HTMLElement !== "undefined") {
  const originalGetBoundingClientRect =
    HTMLElement.prototype.getBoundingClientRect;

  HTMLElement.prototype.getBoundingClientRect = function getBoundingClientRectPatched(
    this: HTMLElement,
  ): DOMRect {
    const rect = originalGetBoundingClientRect.call(this);
    if (rect.width === 0 && rect.height === 0) {
      return {
        width: DEFAULT_WIDTH,
        height: DEFAULT_HEIGHT,
        top: 0,
        left: 0,
        bottom: DEFAULT_HEIGHT,
        right: DEFAULT_WIDTH,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      } as DOMRect;
    }
    return rect;
  };

  const originalOffsetWidth = Object.getOwnPropertyDescriptor(
    HTMLElement.prototype,
    "offsetWidth",
  );
  Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
    configurable: true,
    get(this: HTMLElement): number {
      const actual = originalOffsetWidth?.get
        ? (originalOffsetWidth.get.call(this) as number)
        : 0;
      return actual || DEFAULT_WIDTH;
    },
  });

  const originalOffsetHeight = Object.getOwnPropertyDescriptor(
    HTMLElement.prototype,
    "offsetHeight",
  );
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
    configurable: true,
    get(this: HTMLElement): number {
      const actual = originalOffsetHeight?.get
        ? (originalOffsetHeight.get.call(this) as number)
        : 0;
      return actual || DEFAULT_HEIGHT;
    },
  });
}

if (typeof HTMLDialogElement !== "undefined") {
  if (typeof HTMLDialogElement.prototype.showModal !== "function") {
    HTMLDialogElement.prototype.showModal = function showModalPolyfill(
      this: HTMLDialogElement,
    ): void {
      this.open = true;
      this.setAttribute("open", "");
    };
  }
  if (typeof HTMLDialogElement.prototype.close !== "function") {
    HTMLDialogElement.prototype.close = function closePolyfill(
      this: HTMLDialogElement,
    ): void {
      this.open = false;
      this.removeAttribute("open");
    };
  }
}

function installDefaultMatchMedia(): void {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: vi.fn().mockImplementation((query: string): MediaQueryList => {
      const isDarkQuery =
        query.includes("prefers-color-scheme: dark") ||
        query.includes("(prefers-color-scheme:dark)");
      return {
        matches: isDarkQuery,
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn().mockReturnValue(false),
      };
    }),
  });
}

function installDefaultClipboard(): void {
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    writable: true,
    value: {
      writeText: vi.fn().mockResolvedValue(undefined),
      readText: vi.fn().mockResolvedValue(""),
    },
  });
}

function ensureMetaThemeColor(): void {
  let meta = document.querySelector('meta[name="theme-color"]');
  if (!meta) {
    meta = document.createElement("meta");
    meta.setAttribute("name", "theme-color");
    meta.setAttribute("id", "meta-theme-color");
    document.head.appendChild(meta);
  }
  meta.setAttribute("content", "#090D16");
}

function resetDomAndUrlState(): void {
  window.localStorage.clear();
  document.documentElement.removeAttribute("data-theme");
  window.history.replaceState(null, "", "/");
  ensureMetaThemeColor();
  delete (window as unknown as { __xss?: unknown }).__xss;
}

installDefaultMatchMedia();
installDefaultClipboard();
ensureMetaThemeColor();

beforeEach(() => {
  resetDomAndUrlState();
  installDefaultMatchMedia();
  installDefaultClipboard();
});

afterEach(() => {
  cleanup();
  resetDomAndUrlState();
  vi.restoreAllMocks();
});
