// @ts-check
// The gallery site at https://max-models.github.io/gallery/.
import { defineDocs } from '@max-models/starlight-theme';

export default defineDocs({
	repo: "gallery",
	owner: "max-models",
	title: "max-models gallery",
	description: "Computational studies with the max-models codes: verification, method demonstrations and examples.",
	nav: [{ label: 'Studies', link: '/studies/' }],
	sidebar: [
		{ label: 'Studies', items: [{ autogenerate: { directory: 'studies' } }] },
	],
});
