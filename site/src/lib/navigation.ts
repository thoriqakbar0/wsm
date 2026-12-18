export const repository = 'https://github.com/thoriqakbar0/wsm';
export const navigation = [
  { title: 'Get started', pages: [
    { title: 'Introduction', href: '/' },
    { title: 'Quickstart', href: '/docs/quickstart/' },
    { title: 'Inkling Small', href: '/docs/inkling/' },
    { title: 'Experiment traces', href: '/docs/experiments/' },
    { title: 'Python editing', href: '/docs/coding/' },
  ] },
  { title: 'Reference', pages: [
    { title: 'Architecture', href: '/docs/architecture/' },
    { title: 'CLI commands', href: '/docs/cli/' },
    { title: 'Research', href: '/docs/research/' },
  ] },
];
export const pages = navigation.flatMap((group) => group.pages);
