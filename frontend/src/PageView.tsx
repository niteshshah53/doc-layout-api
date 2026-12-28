import type { Block, Page } from "./api";
import { COLOURS, groupOf, type Group } from "./regions";

interface Props {
  page: Page;
  hidden: Set<Group>;
  showOrder: boolean;
  selected: number | null;
  onSelect: (index: number) => void;
}

/**
 * The page with its regions. The viewBox has the size of the page in pixels, so
 * the boxes can be drawn with the numbers from the API and always fit the image.
 */
export function PageView({ page, hidden, showOrder, selected, onSelect }: Props) {
  const regions = page.blocks
    .map((block, index) => ({ ...block, index, group: groupOf(block.label) }))
    .filter((region) => !hidden.has(region.group));
  // The numbers stand in the margin, left of each region.
  const size = page.width / 75;
  const spot = (box: Block["box"]) => ({
    x: Math.max(size, box.x1 - size * 1.3),
    y: box.y1 + size,
  });
  const path = regions.map(({ box }) => `${spot(box).x},${spot(box).y}`).join(" ");

  return (
    <svg
      className="page"
      viewBox={`0 0 ${page.width} ${page.height}`}
      role="img"
      aria-label={`Page ${page.number} with ${regions.length} marked regions`}
    >
      <image href={page.image} width={page.width} height={page.height} />
      {regions.map(({ index, label, group, box }) => (
        <rect
          key={index}
          className={index === selected ? "region selected" : "region"}
          x={box.x1}
          y={box.y1}
          width={box.x2 - box.x1}
          height={box.y2 - box.y1}
          fill={COLOURS[group]}
          stroke={COLOURS[group]}
          onClick={() => onSelect(index)}
        >
          <title>{label}</title>
        </rect>
      ))}
      {showOrder && (
        <g className="order">
          <polyline points={path} />
          {regions.map(({ index, group, box }) => (
            <g key={index} transform={`translate(${spot(box).x} ${spot(box).y})`}>
              <circle r={size} fill={COLOURS[group]} />
              <text fontSize={size * 1.15} dy={size * 0.4}>
                {index + 1}
              </text>
            </g>
          ))}
        </g>
      )}
    </svg>
  );
}
