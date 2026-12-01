const make = (paths) =>
  function Icon(props) {
    return (
      <svg
        width="16"
        height="16"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        {...props}
      >
        {paths.map((d) => (
          <path key={d} d={d} />
        ))}
      </svg>
    )
  }

export const IconDash = make(['M3 13h8V3H3zM13 21h8V11h-8zM13 3v6h8V3zM3 21h8v-6H3z'])
export const IconUpload = make(['M12 16V4M7 9l5-5 5 5', 'M4 20h16'])
export const IconHalfHour = make(['M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z', 'M12 6v6h-4', 'M12 2v2', 'M12 20v2'])
export const IconDay = make(['M4 5h16v16H4z', 'M4 9h16', 'M8 3v4', 'M16 3v4'])
export const IconWeek = make(['M4 5h16v16H4z', 'M4 10h16', 'M8 14h2M14 14h2M8 17h2M14 17h2'])
export const IconMonth = make(['M4 5h16v16H4z', 'M4 9h16', 'M9 13h6M9 17h4'])
export const IconYear = make([
  'M12 2v4M12 18v4M4.9 4.9l2.8 2.8M16.3 16.3l2.8 2.8M2 12h4M18 12h4M4.9 19.1l2.8-2.8M16.3 7.7l2.8-2.8',
  'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z',
])
export const IconBolt = make(['M13 2 5 14h6l-1 8 9-13h-6z'])
export const IconDownload = make(['M12 3v12M7 10l5 5 5-5', 'M4 21h16'])
export const IconChevron = make(['m6 9 6 6 6-6'])
