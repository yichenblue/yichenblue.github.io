/*
 * Illustrative visit-focus zones, not official park boundaries or navigation
 * geometry. Coordinates use [latitude, longitude]. Existing itinerary routes
 * and POI locations remain the source of truth for travel and navigation.
 */
window.ATLAS_REGIONS = [
  {
    id: 'zion', short: 'Zion',
    name: 'Zion 锡安',
    en: 'Zion National Park',
    color: '#547c62',
    center: [37.247, -112.961],
    days: ['d2'],
    poiIds: ['zion-parus', 'zion-lodge', 'zion-riverside', 'zion-canyon-overlook'],
    focusBounds: [[37.190, -113.000], [37.299, -112.929]],
    polygons: [
      [
        [37.195, -112.994], [37.211, -112.995], [37.258, -112.966],
        [37.292, -112.957], [37.294, -112.941], [37.254, -112.947],
        [37.204, -112.974], [37.195, -112.981], [37.195, -112.994]
      ],
      [
        [37.207, -112.953], [37.219, -112.953], [37.220, -112.937],
        [37.211, -112.934], [37.207, -112.941], [37.207, -112.953]
      ]
    ],
    note: '游览重点区域·示意'
  },
  {
    id: 'bryce', short: 'Bryce',
    name: 'Bryce 布莱斯',
    en: 'Bryce Canyon National Park',
    color: '#547c62',
    center: [37.619, -112.163],
    days: ['d3'],
    poiIds: ['bryce-sunrise', 'bryce-sunset', 'bryce-inspiration', 'bryce-point'],
    focusBounds: [[37.597, -112.181], [37.639, -112.144]],
    polygons: [
      [
        [37.602, -112.173], [37.625, -112.175], [37.633, -112.168],
        [37.632, -112.156], [37.608, -112.150], [37.601, -112.157],
        [37.602, -112.173]
      ]
    ],
    note: '游览重点区域·示意'
  },
  {
    id: 'capitol-reef', short: 'Capitol Reef',
    name: 'Capitol Reef 圆顶礁',
    en: 'Capitol Reef · Fruita Area',
    color: '#547c62',
    center: [38.296, -111.267],
    days: ['d4'],
    poiIds: [
      'reef-castle', 'reef-scenic', 'reef-panorama', 'reef-goosenecks',
      'reef-sunset', 'reef-dome', 'reef-petroglyph'
    ],
    focusBounds: [[38.275, -111.316], [38.318, -111.213]],
    polygons: [
      [
        [38.289, -111.310], [38.311, -111.304], [38.312, -111.289],
        [38.300, -111.267], [38.297, -111.221], [38.281, -111.219],
        [38.282, -111.270], [38.289, -111.292], [38.289, -111.310]
      ]
    ],
    note: '游览重点区域·示意'
  },
  {
    id: 'page', short: 'Page',
    name: 'Page · 鲍威尔湖',
    en: 'Page · Lake Powell',
    color: '#4e82a0',
    center: [36.933, -111.500],
    days: ['d5'],
    poiIds: ['wahweap-overlook', 'glen-canyon-dam', 'horseshoe-bend'],
    focusBounds: [[36.866, -111.531], [36.988, -111.471]],
    polygons: [
      [
        [36.872, -111.524], [36.886, -111.525], [36.938, -111.508],
        [36.979, -111.512], [36.982, -111.494], [36.944, -111.477],
        [36.925, -111.480], [36.875, -111.495], [36.872, -111.524]
      ]
    ],
    note: '游览重点区域·示意'
  },
  {
    id: 'grand-canyon', short: 'South Rim',
    name: '大峡谷南缘',
    en: 'Grand Canyon · South Rim',
    color: '#547c62',
    center: [36.060, -112.109],
    days: ['d5', 'd6'],
    poiIds: [
      'canyon-mather', 'canyon-yavapai', 'canyon-village',
      'canyon-hopi', 'canyon-desert-view'
    ],
    focusBounds: [[36.052, -112.161], [36.079, -112.100]],
    polygons: [
      [
        [36.070, -112.163], [36.078, -112.155], [36.069, -112.120],
        [36.066, -112.101], [36.054, -112.102], [36.052, -112.145],
        [36.060, -112.157], [36.070, -112.163]
      ],
      [
        [36.037, -111.836], [36.048, -111.837], [36.050, -111.824],
        [36.042, -111.816], [36.035, -111.824], [36.037, -111.836]
      ]
    ],
    note: '游览重点区域·示意'
  },
  {
    id: 'las-vegas', short: 'Las Vegas',
    name: 'Las Vegas 拉斯维加斯',
    en: 'Las Vegas · Strip & Fremont',
    color: '#8c8274',
    center: [36.117, -115.172],
    days: ['d8'],
    poiIds: ['bellagio', 'venetian', 'fremont-street'],
    focusBounds: [[36.100, -115.188], [36.184, -115.128]],
    polygons: [
      [
        [36.106, -115.182], [36.126, -115.180], [36.131, -115.168],
        [36.122, -115.160], [36.106, -115.162], [36.106, -115.182]
      ],
      [
        [36.166, -115.154], [36.177, -115.152], [36.178, -115.137],
        [36.166, -115.134], [36.166, -115.154]
      ]
    ],
    note: '游览重点区域·示意'
  }
];
