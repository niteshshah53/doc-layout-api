/** The model knows 17 labels. Five groups are enough colours for one page. */
export const GROUPS = ["Headings", "Text", "Tables", "Pictures", "Header and footer"] as const;
export type Group = (typeof GROUPS)[number];

export const COLOURS: Record<Group, string> = {
  Headings: "#2563c9",
  Text: "#12805c",
  Tables: "#c46a00",
  Pictures: "#b8429b",
  "Header and footer": "#66757d",
};

const GROUP_OF_LABEL: Record<string, Group> = {
  Title: "Headings",
  "Section-header": "Headings",
  Table: "Tables",
  Form: "Tables",
  "Key-Value Region": "Tables",
  "Document Index": "Tables",
  Picture: "Pictures",
  "Page-header": "Header and footer",
  "Page-footer": "Header and footer",
};

export function groupOf(label: string): Group {
  return GROUP_OF_LABEL[label] ?? "Text";
}
